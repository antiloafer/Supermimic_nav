"""Analytic BeyondMimic & V1 Omnidirectional Walking reward suite in torch.

One differentiable implementation shared by the simulator side (ManagerBasedRlEnv / tests / logging)
and the imagination side (world-model AnalyticHeads / ImagStep BPTT).

When ``cfg.omni_walk=False`` (default), reproduces ``mjlab.tasks.tracking.mdp.rewards`` and all
paper / ``lean35kfs`` deviations identically for 100% backward compatibility.

When ``cfg.omni_walk=True``, computes the reconciled V1 omnidirectional agile walking reward suite:
  * Dual-scale coarse-Gaussian + fine-Charbonnier local heading linear velocity & world-Z yaw-rate tracking;
  * Causal EMA windowed velocity-drift penalty ``omni_vel_win``;
  * Decoupled local torso height & gravity upright prior (``w_root_pos = w_root_ori = 0``), yaw-reanchored
    body linear/angular velocities, and anisotropic 14-body style weights (ankles XY=0.15 vs swing Z=0.85);
  * 3-point lever-arm transported sole stance slip penalty ``omni_slip``, asymmetric swing-foot clearance
    shaping ``omni_clear``, and quiet stand-lock penalty ``omni_stand``;
  * 2nd-order action smoothness ``action_acc_l2``, command-relative yaw-rate overshoot hinge ``yaw_err_hinge``,
    and 3-axis body-frame IMU gyro saturation hinge ``gyro_sat_hinge``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_quat

from supermimic.kinematics.rotations import heading_quat, rotvec_from_quat

# Three sole keypoints in ankle_roll_link frame (g1.xml foot capsules sit at z=-0.025, r=0.01 -> sole z=-0.035 m):
# heel (-0.04, 0, -0.035), center (+0.04, 0, -0.035), toe (+0.12, 0, -0.035).
SOLE_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (-0.04, 0.0, -0.035),
    (0.04, 0.0, -0.035),
    (0.12, 0.0, -0.035),
)

OMNI_EXTRA_REWARD_NAMES: tuple[str, ...] = (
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

FREE_WALK_REWARD_NAMES: tuple[str, ...] = (
    "free_lin_vel",
    "free_ang_vel",
    "free_vel_win",
    "free_stand",
    "world_upright",
    "torso_ang_vel_xy",
    "waist_posture",
    "tilt_hinge",
    "elbow_hyperext",
    "arm_posture",
    "free_slip",
    "free_clear",
    "free_flight",
    "free_alternate_support",
    "base_z_vel",
    "leg_symmetry_reg",
    "joint_limit",
    "action_rate_l2",
    "action_acc_l2",
    "joint_torque",
    "joint_vel_hinge",
    "gyro_sat_hinge",
)

FOOTSTEP_WALK_REWARD_NAMES: tuple[str, ...] = (
    "footstep_landing_xy",
    "footstep_landing_z_yaw",
    "footstep_stance_anchor",
    "footstep_swing_clearance",
    "footstep_soft_touchdown",
    "footstep_stance_slip",
    "footstep_ds_stand",
    "footstep_free_flight",
    "footstep_pelvis_yaw",
    "footstep_leg_posture",
    "world_upright",
    "torso_ang_vel_xy",
    "waist_posture",
    "tilt_hinge",
    "elbow_hyperext",
    "arm_posture",
    "base_z_vel",
    "joint_limit",
    "action_rate_l2",
    "action_acc_l2",
    "joint_torque",
    "joint_vel_hinge",
    "gyro_sat_hinge",
)
FOOTSTEP_WALK_REWARD_TERM_NAMES: tuple[str, ...] = FOOTSTEP_WALK_REWARD_NAMES

# Exact 29-DoF G1 joint indices (G1_JOINT_NAMES order):
# Legs 0..11, Waist 12..14 (yaw=12, roll=13, pitch=14), Arms 15..28.
_SH_PITCH_IDS: tuple[int, int] = (15, 22)
_SH_ROLL_YAW_IDS: tuple[int, int, int, int] = (16, 17, 23, 24)
_ELBOW_IDS: tuple[int, int] = (18, 25)
_WRIST_IDS: tuple[int, int, int, int, int, int] = (19, 20, 21, 26, 27, 28)
_G1_DEFAULT_Q0: tuple[float, ...] = (
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
)


@dataclass
class TrackingRewardCfg:
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin_vel: float = 1.0
    w_body_ang_vel: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    dt: float = 0.02
    # Waist-locked robot: squared actions at the locked slots (they move nothing). Empty = term is identically 0.
    locked_action_ids: tuple[int, ...] = ()
    w_locked_action: float = 0.0
    # DEVIATION from the paper when w_tilt_hinge != 0 (default off): -|w| * max(0, tilt_err - knee) with tilt_err the
    # angle between robot and reference pelvis projected gravity, the quantity the deploy runner aborts on (> 20 deg).
    w_tilt_hinge: float = 0.0
    tilt_hinge_knee: float = 0.21  # rad (12 deg)
    # DEVIATION from the paper when w_joint_torque != 0 (default off): -|w| * sum_j jw_j * (tau_j / effort_j)^2 with
    # tau = kp (q0 + scale a - q) - kd dq the PD torque the actuator is asked for (not clipped), aimed at the waist /
    # knee heating seen on the real robot. Needs the `pd` constants passed to tracking_reward_terms.
    w_joint_torque: float = 0.0
    # DEVIATION from the paper when w_joint_vel_hinge != 0 (default off): -|w| * sum_j max(0, |dq_j| - thr)^2 over
    # joint_vel_hinge_ids [rad/s], aimed at the knee over-speed the deploy runner aborts on (0.8 x 20 rad/s on ground).
    w_joint_vel_hinge: float = 0.0
    joint_vel_hinge_ids: tuple[int, ...] = ()
    joint_vel_hinge_thr: float = 12.0
    joint_vel_hinge_thrs: tuple[float, ...] = ()  # optional per-joint thresholds matching joint_vel_hinge_ids
    # DEVIATION from the paper when w_yaw_rate_hinge != 0 (default off): -|w| * max(0, |w_z| - thr)^2 with w_z the
    # pelvis body-frame z angular velocity [rad/s], aimed at the yaw spins that saturate the real gyro (500 deg/s).
    w_yaw_rate_hinge: float = 0.0
    yaw_rate_hinge_thr: float = 7.5
    # V1 Omnidirectional Agile Walking mode (default off -> 100% backward compatible).
    omni_walk: bool = False
    w_omni_lin_vel: float = 1.0
    w_omni_ang_vel: float = 1.0
    w_omni_vel_win: float = -2.5
    w_omni_upright: float = 1.0
    w_omni_slip: float = -0.5
    w_omni_clear: float = -12.0
    w_omni_stand: float = -0.8
    w_action_acc: float = -0.05
    w_yaw_err_hinge: float = -0.15
    yaw_err_hinge_thr: float = 0.60
    w_gyro_sat_hinge: float = -0.10
    gyro_sat_thr: float = 7.5
    # Indices in TRACKED_BODIES: left_ankle_roll_link=3, right_ankle_roll_link=6; hips/knees=(1, 2, 4, 5).
    ankle_body_indices: tuple[int, int] = (3, 6)
    hip_knee_body_indices: tuple[int, ...] = (1, 2, 4, 5)
    # V2 Free-Walk mode (default off -> 100% backward compatible with legacy & V1 omni_walk).
    free_walk: bool = False
    stand_pelvis_z: float = 0.757
    w_free_lin_vel: float = 1.0
    w_free_ang_vel: float = 1.0
    w_free_vel_win: float = -2.0
    w_free_stand: float = -1.0
    w_world_upright: float = 1.0
    w_torso_ang_vel_xy: float = -0.35
    w_waist_posture: float = -0.8
    w_elbow_hyperext: float = -8.0
    elbow_cap_rad: float = 1.30
    w_arm_posture: float = -0.6
    w_free_slip: float = -0.6
    w_free_clear: float = -12.0
    w_free_flight: float = -2.0
    w_free_alternate_support: float = -0.5
    free_support_lag_steps: int = 15
    w_base_z_vel: float = -0.5
    w_leg_sym_reg: float = -0.15
    # Discrete Footstep-Walk mode (default off -> 100% backward compatible with legacy, omni_walk & free_walk).
    footstep_walk: bool = False
    w_footstep_xy: float = 1.5
    w_footstep_zyaw: float = 1.5
    w_footstep_stance: float = 1.0
    w_footstep_clear: float = -250.0
    w_footstep_touchdown: float = -2.5
    w_footstep_slip: float = -0.8
    w_footstep_ds_stand: float = -1.2
    w_footstep_flight: float = -2.0
    w_footstep_pelvis_yaw: float = -0.35
    w_footstep_leg_posture: float = -0.15
    footstep_ds_land_scale: float = 0.12

    def __post_init__(self) -> None:
        if self.free_support_lag_steps < 1:
            raise ValueError("free_support_lag_steps must be at least one control step")

    @property
    def max_step_reward(self) -> float:
        if self.footstep_walk:
            return self.dt * (
                3.0 * self.w_footstep_xy
                + 1.5 * self.w_footstep_zyaw
                + 1.2 * self.w_footstep_stance
                + 1.05 * self.w_world_upright
            )
        if self.free_walk:
            return self.dt * (
                2.5 * self.w_free_lin_vel
                + 1.5 * self.w_free_ang_vel
                + 1.05 * self.w_world_upright
                + abs(self.w_free_alternate_support)
            )
        if not self.omni_walk:
            return self.dt * (
                self.w_body_pos
                + self.w_body_ori
                + self.w_body_lin_vel
                + self.w_body_ang_vel
                + self.w_root_pos
                + self.w_root_ori
            )
        return self.dt * (
            2.5 * self.w_omni_lin_vel
            + 1.5 * self.w_omni_ang_vel
            + 0.7 * self.w_omni_upright
            + self.w_body_pos
            + self.w_body_ori
            + self.w_body_lin_vel
            + self.w_body_ang_vel
        )


def reanchor_reference(
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_anchor_pos_w: torch.Tensor,
    ref_anchor_quat_w: torch.Tensor,
    robot_anchor_pos_w: torch.Tensor,
    robot_anchor_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express the reference bodies in a frame that shares the robot anchor's xy position and yaw.

    Exactly mjlab's ``update_relative_body_poses``: z, roll and pitch stay those of the reference.
    Shapes: bodies (N, B, ·), anchors (N, ·).
    """
    nb = ref_body_pos_w.shape[-2]
    delta_pos = robot_anchor_pos_w.clone()
    delta_pos = torch.cat([delta_pos[..., :2], ref_anchor_pos_w[..., 2:3]], dim=-1)  # (N,3)
    delta_ori = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(ref_anchor_quat_w)))  # (N,4)
    delta_ori_b = delta_ori[..., None, :].expand(*delta_ori.shape[:-1], nb, 4)
    rel_quat = quat_mul(delta_ori_b, ref_body_quat_w)
    rel_pos = delta_pos[..., None, :] + quat_apply(delta_ori_b, ref_body_pos_w - ref_anchor_pos_w[..., None, :])
    return rel_pos, rel_quat


def _sq_quat_err(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Squared geodesic angle between quaternions, smooth with finite gradient at exact zero error."""
    v = rotvec_from_quat(quat_mul(q1, quat_inv(q2)))
    return (v * v).sum(-1)


def _proj_grav(q_wxyz: torch.Tensor) -> torch.Tensor:
    g = torch.zeros_like(q_wxyz[..., :3])
    g[..., 2] = -1.0
    return quat_apply_inverse(q_wxyz, g)


def tilt_error_angle(robot_root_quat_w: torch.Tensor, ref_root_quat_w: torch.Tensor) -> torch.Tensor:
    """Angle [rad] between robot and reference pelvis projected gravity (deploy/core.py tilt check), smooth at 0."""
    gr = _proj_grav(robot_root_quat_w)
    gm = _proj_grav(ref_root_quat_w)
    cross = torch.sqrt((torch.cross(gr, gm, dim=-1) ** 2).sum(-1) + 1e-12)
    return torch.atan2(cross, (gr * gm).sum(-1))


def yaw_rate_hinge_value(root_ang_vel_b: torch.Tensor, thr: float) -> torch.Tensor:
    """max(0, |w_z| - thr)^2 of the pelvis body-frame angular velocity (…, 3)."""
    return (root_ang_vel_b[..., 2].abs() - thr).clamp(min=0.0) ** 2


def sole_points_fk(
    ankle_pos_w: torch.Tensor,
    ankle_quat_w: torch.Tensor,
    ankle_lin_vel_w: torch.Tensor,
    ankle_ang_vel_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute world-frame positions and lever-arm transported linear velocities of the 3 sole keypoints.

    Args:
        ankle_pos_w: (..., 3) world position of ``ankle_roll_link`` origin(s).
        ankle_quat_w: (..., 4) world orientation (wxyz) of ``ankle_roll_link``.
        ankle_lin_vel_w: (..., 3) world linear velocity of ``ankle_roll_link`` origin(s).
        ankle_ang_vel_w: (..., 3) world angular velocity of ``ankle_roll_link``.

    Returns:
        sole_pos_w: (..., 3, 3) world positions for [heel, center, toe].
        sole_vel_w: (..., 3, 3) world linear velocities ``v_ankle + omega_ankle x (R_ankle r_p)``.
    """
    offs = torch.tensor(SOLE_OFFSETS, dtype=ankle_pos_w.dtype, device=ankle_pos_w.device)  # (3, 3)
    lead = ankle_pos_w.shape[:-1]
    q_exp = ankle_quat_w[..., None, :].expand(*lead, 3, 4)
    r_exp = offs.reshape(*(1,) * len(lead), 3, 3).expand(*lead, 3, 3)
    r_w = quat_apply(q_exp, r_exp)  # (..., 3, 3)
    sole_pos_w = ankle_pos_w[..., None, :] + r_w
    omega_exp = ankle_ang_vel_w[..., None, :].expand_as(r_w)
    sole_vel_w = ankle_lin_vel_w[..., None, :] + torch.cross(omega_exp, r_w, dim=-1)
    return sole_pos_w, sole_vel_w


def compute_omni_vel_error_vec(
    root_quat_w: torch.Tensor,
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_b: torch.Tensor,
    cmd_vel: torch.Tensor,
) -> torch.Tensor:
    """Weighted 3-axis local velocity error ``[vx_h - vx*, sqrt(1.5)*(vy_h - vy*), 0.5*(wz_w - wz*)]``."""
    hq = heading_quat(root_quat_w)
    v_h = quat_apply_inverse(hq, root_lin_vel_w)
    wz_w = quat_apply(root_quat_w, root_ang_vel_b)[..., 2]
    ex = v_h[..., 0] - cmd_vel[..., 0]
    ey = math.sqrt(1.5) * (v_h[..., 1] - cmd_vel[..., 1])
    ew = 0.5 * (wz_w - cmd_vel[..., 2])
    return torch.stack([ex, ey, ew], dim=-1)


def update_ema_vel_err(ema_prev: torch.Tensor, e_v_vec: torch.Tensor, alpha: float = 0.08) -> torch.Tensor:
    """Causal EMA velocity-bias accumulator ``(1 - alpha) * ema_prev + alpha * e_v_vec``."""
    return (1.0 - alpha) * ema_prev + alpha * e_v_vec


def tracking_reward_terms(
    *,
    robot_body_pos_w: torch.Tensor,
    robot_body_quat_w: torch.Tensor,
    robot_body_lin_vel_w: torch.Tensor,
    robot_body_ang_vel_w: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor,
    ref_body_ang_vel_w: torch.Tensor,
    anchor_index: int,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    joint_pos: torch.Tensor,
    soft_limits: torch.Tensor,  # (29, 2) or (N, 29, 2)
    cfg: TrackingRewardCfg,
    robot_root_quat_w: torch.Tensor | None = None,
    ref_root_quat_w: torch.Tensor | None = None,
    pd: dict[str, torch.Tensor] | None = None,  # kp, kd, effort, scale, q0, jw: (29,) each
    joint_vel: torch.Tensor | None = None,
    root_ang_vel_b: torch.Tensor | None = None,  # (N, 3) pelvis angular velocity, body frame
    cmd_vel: torch.Tensor | None = None,  # (N, 3) commanded [vx*, vy*, wz*]
    walk_mask: torch.Tensor | None = None,  # (N,) or (N, 1) walk gate m_walk in [0, 1]
    ema_vel_err: torch.Tensor | None = None,  # (N, 3) causal EMA velocity error
    prev_prev_action: torch.Tensor | None = None,  # (N, 29) action a_{t-2}
    roughness_amp: torch.Tensor | float | None = None,  # (N,) or scalar [m]
    root_lin_vel_w: torch.Tensor | None = None,  # (N, 3) pelvis linear velocity, world frame
) -> dict[str, torch.Tensor]:
    """Per-term weighted, dt-scaled rewards (N,) plus 'total'."""
    ra_pos = robot_body_pos_w[..., anchor_index, :]
    ra_quat = robot_body_quat_w[..., anchor_index, :]
    ma_pos = ref_body_pos_w[..., anchor_index, :]
    ma_quat = ref_body_quat_w[..., anchor_index, :]
    nb = ref_body_pos_w.shape[-2]
    delta_ori = yaw_quat(quat_mul(ra_quat, quat_inv(ma_quat)))  # (..., 4)
    delta_ori_b = delta_ori[..., None, :].expand(*delta_ori.shape[:-1], nb, 4)
    rel_pos, rel_quat = reanchor_reference(ref_body_pos_w, ref_body_quat_w, ma_pos, ma_quat, ra_pos, ra_quat)

    e_root_pos = ((ma_pos - ra_pos) ** 2).sum(-1)
    e_root_ori = _sq_quat_err(ma_quat, ra_quat)

    if not cfg.omni_walk:
        e_body_pos_norm = ((rel_pos - robot_body_pos_w) ** 2).sum(-1).mean(-1) / (cfg.std_body_pos**2)
        e_body_ori_norm = _sq_quat_err(rel_quat, robot_body_quat_w).mean(-1) / (cfg.std_body_ori**2)
        e_body_lin_norm = ((ref_body_lin_vel_w - robot_body_lin_vel_w) ** 2).sum(-1).mean(-1) / (cfg.std_body_lin_vel**2)
        e_body_ang_norm = ((ref_body_ang_vel_w - robot_body_ang_vel_w) ** 2).sum(-1).mean(-1) / (cfg.std_body_ang_vel**2)
    else:
        # Yaw-reanchor reference body linear & angular velocities so heading drift after slip is never falsely penalized.
        ref_lin_re = quat_apply(delta_ori_b, ref_body_lin_vel_w)
        ref_ang_re = quat_apply(delta_ori_b, ref_body_ang_vel_w)
        pos_diff = rel_pos - robot_body_pos_w  # (..., B, 3)
        ori_sq = _sq_quat_err(rel_quat, robot_body_quat_w)  # (..., B)
        lin_sq = ((ref_lin_re - robot_body_lin_vel_w) ** 2).sum(-1)  # (..., B)
        ang_sq = ((ref_ang_re - robot_body_ang_vel_w) ** 2).sum(-1)  # (..., B)

        max_ank = max(cfg.ankle_body_indices) if cfg.ankle_body_indices else -1
        if nb > max_ank and max_ank >= 0:
            dtype, dev = robot_body_pos_w.dtype, robot_body_pos_w.device
            w_other = torch.ones(nb, dtype=dtype, device=dev)
            for hk in cfg.hip_knee_body_indices:
                if 0 <= hk < nb:
                    w_other[hk] = 0.45
            w_pos = w_other.clone()
            for ak in cfg.ankle_body_indices:
                w_pos[ak] = 0.0  # ankles handled separately with split XY (0.15, std=0.45) vs swing Z (0.85, std=0.05)
                w_other[ak] = 0.35

            ank_idx = list(cfg.ankle_body_indices)
            ank_diff = pos_diff[..., ank_idx, :]  # (..., 2, 3)
            ank_xy_sq = (ank_diff[..., :2] ** 2).sum(-1)  # (..., 2)
            ank_z_sq = ank_diff[..., 2] ** 2  # (..., 2)
            ank_pos_term = (0.15 * (ank_xy_sq / (0.45**2)) + 0.85 * (ank_z_sq / (0.05**2))).sum(-1)
            non_ank_pos_term = (w_pos * (pos_diff**2).sum(-1) / (cfg.std_body_pos**2)).sum(-1)
            pos_denom = w_pos.sum() + float(len(ank_idx)) * (0.15 + 0.85)
            e_body_pos_norm = (non_ank_pos_term + ank_pos_term) / pos_denom

            w_sum = w_other.sum()
            e_body_ori_norm = (w_other * ori_sq).sum(-1) / (w_sum * (cfg.std_body_ori**2))
            e_body_lin_norm = (w_other * lin_sq).sum(-1) / (w_sum * (cfg.std_body_lin_vel**2))
            e_body_ang_norm = (w_other * ang_sq).sum(-1) / (w_sum * (cfg.std_body_ang_vel**2))
        else:
            e_body_pos_norm = (pos_diff**2).sum(-1).mean(-1) / (cfg.std_body_pos**2)
            e_body_ori_norm = ori_sq.mean(-1) / (cfg.std_body_ori**2)
            e_body_lin_norm = lin_sq.mean(-1) / (cfg.std_body_lin_vel**2)
            e_body_ang_norm = ang_sq.mean(-1) / (cfg.std_body_ang_vel**2)

    lo = soft_limits[..., 0]
    hi = soft_limits[..., 1]
    out = (-(joint_pos - lo)).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
    joint_limit = out.sum(-1)
    action_rate = ((action - prev_action) ** 2).sum(-1)
    zeros = torch.zeros_like(action_rate)

    if cfg.locked_action_ids and cfg.w_locked_action != 0.0:
        locked_action = (action[..., list(cfg.locked_action_ids)] ** 2).sum(-1)
    else:
        locked_action = zeros

    rq_w = robot_root_quat_w if robot_root_quat_w is not None else robot_body_quat_w[..., 0, :]
    mq_w = ref_root_quat_w if ref_root_quat_w is not None else ref_body_quat_w[..., 0, :]

    if cfg.w_tilt_hinge != 0.0 and (robot_root_quat_w is not None or cfg.omni_walk) and (ref_root_quat_w is not None or cfg.omni_walk):
        tilt_hinge_val = (tilt_error_angle(rq_w, mq_w) - cfg.tilt_hinge_knee).clamp(min=0.0)
    else:
        tilt_hinge_val = zeros

    if cfg.w_joint_torque != 0.0 and pd is not None and joint_vel is not None:
        tau = pd["kp"] * (pd["q0"] + pd["scale"] * action - joint_pos) - pd["kd"] * joint_vel
        joint_torque_val = (pd["jw"] * (tau / pd["effort"]) ** 2).sum(-1)
    else:
        joint_torque_val = zeros

    if cfg.w_joint_vel_hinge != 0.0 and cfg.joint_vel_hinge_ids and joint_vel is not None:
        dq = joint_vel[..., list(cfg.joint_vel_hinge_ids)]
        if cfg.joint_vel_hinge_thrs and len(cfg.joint_vel_hinge_thrs) == len(cfg.joint_vel_hinge_ids):
            thr_t = torch.tensor(cfg.joint_vel_hinge_thrs, dtype=dq.dtype, device=dq.device)
            joint_vel_hinge_val = ((dq.abs() - thr_t).clamp(min=0.0) ** 2).sum(-1)
        else:
            joint_vel_hinge_val = ((dq.abs() - cfg.joint_vel_hinge_thr).clamp(min=0.0) ** 2).sum(-1)
    else:
        joint_vel_hinge_val = zeros

    if cfg.w_yaw_rate_hinge != 0.0 and root_ang_vel_b is not None:
        yaw_rate_hinge_val = yaw_rate_hinge_value(root_ang_vel_b, cfg.yaw_rate_hinge_thr)
    else:
        yaw_rate_hinge_val = zeros

    dt = cfg.dt

    # Omnidirectional locomotion & smoothness terms (all identically 0 when omni_walk=False).
    if cfg.omni_walk:
        rv_w = root_lin_vel_w if root_lin_vel_w is not None else robot_body_lin_vel_w[..., 0, :]
        rw_b = root_ang_vel_b if root_ang_vel_b is not None else quat_apply_inverse(rq_w, robot_body_ang_vel_w[..., 0, :])
        hq_rob = heading_quat(rq_w)
        v_h = quat_apply_inverse(hq_rob, rv_w)  # (..., 3)
        wz_w = quat_apply(rq_w, rw_b)[..., 2]  # (...,)

        if cmd_vel is None:
            ref_v_h = quat_apply_inverse(heading_quat(mq_w), ref_body_lin_vel_w[..., 0, :])
            cmd = torch.stack([ref_v_h[..., 0], ref_v_h[..., 1], ref_body_ang_vel_w[..., 0, 2]], dim=-1)
        else:
            cmd = cmd_vel

        if walk_mask is None:
            m_walk = ((cmd[..., :2].norm(dim=-1) > 0.06) | (cmd[..., 2].abs() > 0.10)).to(action.dtype)
        else:
            m_walk = walk_mask.squeeze(-1).to(action.dtype) if walk_mask.dim() > action_rate.dim() else walk_mask.to(action.dtype)

        # 1. Dual-scale local velocity tracking (Gaussian coarse + smooth-Charbonnier fine):
        exy_sq = (v_h[..., 0] - cmd[..., 0]) ** 2 + 1.5 * ((v_h[..., 1] - cmd[..., 1]) ** 2)
        epsi = wz_w - cmd[..., 2]
        r_lin_raw = 1.2 * torch.exp(-exy_sq / (0.50**2)) + 1.3 * torch.exp(-(torch.sqrt(exy_sq + 1e-4) - 0.01) / 0.12)
        r_ang_raw = 0.7 * torch.exp(-(epsi**2) / (0.80**2)) + 0.8 * torch.exp(-(torch.sqrt(epsi**2 + 1e-4) - 0.01) / 0.18)
        omni_lin_vel = dt * cfg.w_omni_lin_vel * r_lin_raw
        omni_ang_vel = dt * cfg.w_omni_ang_vel * r_ang_raw

        # 2. Causal EMA windowed velocity-drift penalty:
        if ema_vel_err is None:
            e_v_now = torch.stack(
                [v_h[..., 0] - cmd[..., 0], math.sqrt(1.5) * (v_h[..., 1] - cmd[..., 1]), 0.5 * epsi], dim=-1
            )
            ema_used = 0.08 * e_v_now
        else:
            ema_used = ema_vel_err
        omni_vel_win = -dt * abs(cfg.w_omni_vel_win) * (ema_used**2).sum(-1)

        # 3. Yaw-invariant local torso height & upright gravity prior:
        dz_torso = ra_pos[..., 2] - ma_pos[..., 2]
        dg_torso = ((_proj_grav(ra_quat) - _proj_grav(ma_quat)) ** 2).sum(-1)
        omni_upright = dt * cfg.w_omni_upright * (
            0.30 * torch.exp(-(dz_torso**2) / (0.12**2)) + 0.40 * torch.exp(-dg_torso / (0.25**2))
        )

        # 4. 3-point lever-arm transported sole slip, swing clearance, and quiet stand-lock:
        if nb > max(cfg.ankle_body_indices):
            ank_idx = list(cfg.ankle_body_indices)
        else:
            ank_idx = [0, min(1, nb - 1)]
        sole_pos_w, sole_vel_w = sole_points_fk(
            robot_body_pos_w[..., ank_idx, :],
            robot_body_quat_w[..., ank_idx, :],
            robot_body_lin_vel_w[..., ank_idx, :],
            robot_body_ang_vel_w[..., ank_idx, :],
        )  # (..., 2, 3, 3)
        if roughness_amp is None:
            r_amp = 0.0
        elif isinstance(roughness_amp, torch.Tensor):
            r_amp = roughness_amp.reshape(*action_rate.shape, 1, 1)
        else:
            r_amp = float(roughness_amp)

        c_st_fp = torch.sigmoid((0.020 + r_amp - sole_pos_w[..., 2]) / 0.005)  # (..., 2, 3)
        v_sole_xy_sq = (sole_vel_w[..., :2] ** 2).sum(-1)  # (..., 2, 3)
        omni_slip = -dt * (abs(cfg.w_omni_slip) / 3.0) * (c_st_fp * v_sole_xy_sq).sum(dim=(-2, -1))

        c_st_f = c_st_fp.amax(dim=-1)  # (..., 2)
        z_min_f = sole_pos_w[..., 2].amin(dim=-1)  # (..., 2)
        v_center_xy = torch.sqrt((sole_vel_w[..., 1, :2] ** 2).sum(-1) + 1e-8)  # (..., 2), index 1 = sole center
        cmd_vxy = torch.sqrt(cmd[..., 0] ** 2 + cmd[..., 1] ** 2 + 1e-8)
        h_des = 0.055 + 0.025 * cmd_vxy  # (...,)
        clear_def = (h_des[..., None] - z_min_f).clamp(min=0.0) ** 2  # (..., 2)
        omni_clear = -dt * abs(cfg.w_omni_clear) * m_walk * ((1.0 - c_st_f) * v_center_xy * clear_def).sum(-1)

        qd_sq = (joint_vel**2).sum(-1) if joint_vel is not None else zeros
        omni_stand = -dt * abs(cfg.w_omni_stand) * (1.0 - m_walk) * (v_h[..., 0] ** 2 + v_h[..., 1] ** 2 + 0.1 * qd_sq)

        # 5. 2nd-order action smoothness + command-relative yaw hinge + 3-axis body gyro saturation hinge:
        if cfg.w_action_acc != 0.0 and prev_prev_action is not None:
            action_acc = -dt * abs(cfg.w_action_acc) * ((action - 2.0 * prev_action + prev_prev_action) ** 2).sum(-1)
        else:
            action_acc = zeros

        if cfg.w_yaw_err_hinge != 0.0:
            yaw_err_hinge = -dt * abs(cfg.w_yaw_err_hinge) * ((epsi.abs() - cfg.yaw_err_hinge_thr).clamp(min=0.0) ** 2)
        else:
            yaw_err_hinge = zeros

        if cfg.w_gyro_sat_hinge != 0.0:
            gyro_sat_hinge = -dt * abs(cfg.w_gyro_sat_hinge) * (((rw_b.abs() - cfg.gyro_sat_thr).clamp(min=0.0) ** 2).sum(-1))
        else:
            gyro_sat_hinge = zeros

        root_pos_term = zeros
        root_ori_term = zeros
    else:
        omni_lin_vel = zeros
        omni_ang_vel = zeros
        omni_vel_win = zeros
        omni_upright = zeros
        omni_slip = zeros
        omni_clear = zeros
        omni_stand = zeros
        action_acc = zeros
        yaw_err_hinge = zeros
        gyro_sat_hinge = zeros
        root_pos_term = dt * cfg.w_root_pos * torch.exp(-e_root_pos / (cfg.std_root_pos**2))
        root_ori_term = dt * cfg.w_root_ori * torch.exp(-e_root_ori / (cfg.std_root_ori**2))

    terms = {
        "motion_global_root_pos": root_pos_term,
        "motion_global_root_ori": root_ori_term,
        "motion_body_pos": dt * cfg.w_body_pos * torch.exp(-e_body_pos_norm),
        "motion_body_ori": dt * cfg.w_body_ori * torch.exp(-e_body_ori_norm),
        "motion_body_lin_vel": dt * cfg.w_body_lin_vel * torch.exp(-e_body_lin_norm),
        "motion_body_ang_vel": dt * cfg.w_body_ang_vel * torch.exp(-e_body_ang_norm),
        "action_rate_l2": dt * cfg.w_action_rate * action_rate,
        "joint_limit": dt * cfg.w_joint_limit * joint_limit,
        "locked_action_l2": dt * cfg.w_locked_action * locked_action,
        "tilt_hinge": dt * cfg.w_tilt_hinge * tilt_hinge_val,
        "joint_torque": dt * cfg.w_joint_torque * joint_torque_val,
        "joint_vel_hinge": dt * cfg.w_joint_vel_hinge * joint_vel_hinge_val,
        "yaw_rate_hinge": -dt * abs(cfg.w_yaw_rate_hinge) * yaw_rate_hinge_val,
        "omni_lin_vel": omni_lin_vel,
        "omni_ang_vel": omni_ang_vel,
        "omni_vel_win": omni_vel_win,
        "omni_upright": omni_upright,
        "omni_slip": omni_slip,
        "omni_clear": omni_clear,
        "omni_stand": omni_stand,
        "action_acc_l2": action_acc,
        "yaw_err_hinge": yaw_err_hinge,
        "gyro_sat_hinge": gyro_sat_hinge,
    }
    total = terms["motion_global_root_pos"]
    for k, v in terms.items():
        if k != "motion_global_root_pos":
            total = total + v
    terms["total"] = total
    return terms


def locked_action_l2(env, action_ids: tuple[int, ...]) -> torch.Tensor:
    """Sum of squared (clean) actions at the slots of locked joints (waist-locked robot)."""
    return env.action_manager.action[:, list(action_ids)].square().sum(-1)


def tilt_hinge(env, command_name: str, knee: float) -> torch.Tensor:
    """max(0, tilt_err - knee) on the simulator (env-side twin of ``tracking_reward_terms``' tilt_hinge)."""
    cmd = env.command_manager.get_term(command_name)
    return (tilt_error_angle(cmd.robot_root_quat_w, cmd.root_quat_w) - knee).clamp(min=0.0)


def yaw_rate_hinge(env, thr: float) -> torch.Tensor:
    """max(0, |pelvis body-z angular velocity| - thr)^2 on the simulator (register with a negative weight)."""
    return yaw_rate_hinge_value(env.scene["robot"].data.root_link_ang_vel_b, thr)


def joint_torque_constants(
    jw: tuple[tuple[str, float], ...],
    jw_default: float,
    device,
    unitree_hip_roll_effort: bool = False,
) -> dict[str, torch.Tensor]:
    """PD constants of the joint-torque term (29-joint G1_JOINT_NAMES order) from mjlab's g1_constants.

    When ``unitree_hip_roll_effort=True``, overrides ``left/right_hip_roll_joint`` effort limit from mjlab's
    139 Nm to 88 Nm (matching Unitree's 29-DoF MJCF and real G1 hardware).
    """
    from supermimic.data.motion_convert import G1_JOINT_NAMES
    from supermimic.deploy.export import constants_from_mjlab

    names = list(G1_JOINT_NAMES)
    c = constants_from_mjlab(names)
    w = dict(jw)
    assert set(w) <= set(names), sorted(set(w) - set(names))
    effort = list(c["effort_limit"])
    if unitree_hip_roll_effort:
        for i, nm in enumerate(names):
            if "hip_roll" in nm:
                effort[i] = 88.0
    out = {
        "kp": c["kp"],
        "kd": c["kd"],
        "effort": effort,
        "scale": c["action_scale"],
        "q0": c["default_joint_pos"],
        "jw": [w.get(n, jw_default) for n in names],
    }
    return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in out.items()}


def leg_joint_vel_hinge_spec(
    vel_frac: float = 0.70,
    knee_cap: float = 12.0,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return ``(leg_joint_ids, per_joint_vel_thrs)`` for all 12 G1 leg joints (indices 0..11)."""
    from supermimic.data.motion_convert import G1_JOINT_NAMES
    from supermimic.deploy.export import constants_from_mjlab

    names = list(G1_JOINT_NAMES)
    vlim = constants_from_mjlab(names)["velocity_limit"]
    ids, thrs = [], []
    for i in range(12):
        ids.append(i)
        thr = float(vel_frac) * float(vlim[i])
        if "knee" in names[i]:
            thr = min(thr, float(knee_cap))
        thrs.append(thr)
    return tuple(ids), tuple(thrs)


# ---------------------------------------------------------------------- Simulator-side omni_walk parity wrappers


class OmniEnvRewardTracker:
    """Per-env state tracker for ``prev_prev_action`` and fallback ``ema_vel_err`` on ``ManagerBasedRlEnv``,
    plus single-evaluation per-step cache of ``tracking_reward_terms`` so sim rewards match ``AnalyticHeads.reward``
    to ``< 2e-5`` in fp32 without recomputing FK/quaternions per reward term."""

    def __init__(self, env, command_name: str, reward_cfg: TrackingRewardCfg, tracked_bodies: tuple[str, ...]):
        self.env = env
        self.command_name = command_name
        self.reward_cfg = reward_cfg
        self.robot = env.scene["robot"]
        bnames = [nm.split("/")[-1] for nm in self.robot.body_names]
        self.tracked_body_ids = torch.tensor([bnames.index(nm) for nm in tracked_bodies], dtype=torch.long, device=env.device)
        self.anchor_index = (
            tracked_bodies.index("torso_link")
            if "torso_link" in tracked_bodies
            else (self.reward_cfg.ankle_body_indices[1] + 1 if len(tracked_bodies) == 14 else 0)
        )

        n, dev = env.num_envs, env.device
        self.prev_prev_action = torch.zeros((n, 29), dtype=torch.float32, device=dev)
        self.last_seen_prev_action = torch.zeros((n, 29), dtype=torch.float32, device=dev)
        self.ema_vel_err = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._cached_step: int = -1
        self._cached_terms: dict[str, torch.Tensor] | None = None

        from supermimic.config import EnvCfg

        ec = EnvCfg()
        self.pd = (
            joint_torque_constants(ec.joint_torque_jw, ec.joint_torque_jw_default, dev, unitree_hip_roll_effort=True)
            if reward_cfg.w_joint_torque != 0.0
            else None
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prev_prev_action[ids] = 0.0
        self.last_seen_prev_action[ids] = 0.0
        self.ema_vel_err[ids] = 0.0
        self._cached_step = -1

    def evaluate(self, update_state: bool = True) -> dict[str, torch.Tensor]:
        step_now = int(getattr(self.env, "common_step_counter", -1))
        if update_state and self._cached_terms is not None and step_now == self._cached_step and step_now >= 0:
            return self._cached_terms

        env = self.env
        robot = self.robot
        cmd = env.command_manager.get_term(self.command_name)
        origins = env.scene.env_origins  # (N, 3)

        # Shift world positions by -env_origins so sole Z and torso Z match StateIO / AnalyticHeads exactly.
        idx = self.tracked_body_ids
        rob_pos_w = robot.data.body_link_pos_w[:, idx, :] - origins[:, None, :]
        rob_quat_w = robot.data.body_link_quat_w[:, idx, :]
        rob_lin_w = robot.data.body_link_lin_vel_w[:, idx, :]
        rob_ang_w = robot.data.body_link_ang_vel_w[:, idx, :]

        ref_pos_w = cmd.body_pos_w - origins[:, None, :]
        ref_quat_w = cmd.body_quat_w
        ref_lin_w = cmd.body_lin_vel_w
        ref_ang_w = cmd.body_ang_vel_w

        rob_root_q = robot.data.root_link_quat_w
        ref_root_q = cmd.root_quat_w
        rob_root_v_w = robot.data.root_link_lin_vel_w
        rob_root_w_b = robot.data.root_link_ang_vel_b

        if len(robot.joint_names) == 29:
            q_j = robot.data.joint_pos
            qd_j = robot.data.joint_vel
            soft_lim = robot.data.soft_joint_pos_limits
        else:
            from supermimic.envs.lock_waist import expand_joints, full_joint_constants, joint_slots

            slots = torch.tensor(joint_slots(robot.joint_names), dtype=torch.long, device=env.device)
            q_j = expand_joints(robot.data.joint_pos, slots, 0.0)
            qd_j = expand_joints(robot.data.joint_vel, slots, 0.0)
            _, soft_lim = full_joint_constants(robot)

        action = env.action_manager.action
        prev_action = env.action_manager.prev_action
        if update_state:
            prev_prev = self.last_seen_prev_action.clone()
            self.prev_prev_action.copy_(prev_prev)
            self.last_seen_prev_action.copy_(prev_action)
        else:
            prev_prev = self.prev_prev_action

        cmd_vel = getattr(cmd, "cmd_vel", None)
        walk_mask = getattr(cmd, "walk_mask", None)
        if cmd_vel is None:
            ref_vh = quat_apply_inverse(heading_quat(ref_root_q), ref_lin_w[:, 0, :])
            cmd_vel = torch.stack([ref_vh[:, 0], ref_vh[:, 1], ref_ang_w[:, 0, 2]], dim=-1)

        cmd_ema = getattr(cmd, "ema_vel_err", None)
        if cmd_ema is not None:
            if update_state:
                # Inside env.step(), reward_manager runs BEFORE command_manager updates cmd.ema_vel_err;
                # roll one causal EMA step on s_{t+1} to match ImagStep._step_omni identically.
                alpha = float(getattr(getattr(cmd, "cfg", None), "ema_vel_alpha", 0.08))
                ev = compute_omni_vel_error_vec(rob_root_q, rob_root_v_w, rob_root_w_b, cmd_vel)
                ema_err = update_ema_vel_err(cmd_ema, ev, alpha=alpha)
            else:
                ema_err = cmd_ema
        else:
            if update_state:
                ev = compute_omni_vel_error_vec(rob_root_q, rob_root_v_w, rob_root_w_b, cmd_vel)
                self.ema_vel_err = update_ema_vel_err(self.ema_vel_err, ev)
            ema_err = self.ema_vel_err

        trib = getattr(env, "_sm_tribology", None)
        rough_amp = trib.roughness_amp if trib is not None else None

        terms = tracking_reward_terms(
            robot_body_pos_w=rob_pos_w,
            robot_body_quat_w=rob_quat_w,
            robot_body_lin_vel_w=rob_lin_w,
            robot_body_ang_vel_w=rob_ang_w,
            ref_body_pos_w=ref_pos_w,
            ref_body_quat_w=ref_quat_w,
            ref_body_lin_vel_w=ref_lin_w,
            ref_body_ang_vel_w=ref_ang_w,
            anchor_index=self.anchor_index,
            action=action,
            prev_action=prev_action,
            joint_pos=q_j,
            soft_limits=soft_lim,
            cfg=self.reward_cfg,
            robot_root_quat_w=rob_root_q,
            ref_root_quat_w=ref_root_q,
            pd=self.pd,
            joint_vel=qd_j,
            root_ang_vel_b=rob_root_w_b,
            cmd_vel=cmd_vel,
            walk_mask=walk_mask,
            ema_vel_err=ema_err,
            prev_prev_action=prev_prev,
            roughness_amp=rough_amp,
            root_lin_vel_w=rob_root_v_w,
        )
        if update_state:
            self._cached_step = step_now
            self._cached_terms = terms
        return terms


def get_omni_reward_tracker(
    env,
    command_name: str,
    reward_cfg: TrackingRewardCfg,
    tracked_bodies: tuple[str, ...],
) -> OmniEnvRewardTracker:
    tracker = getattr(env, "_sm_omni_reward_tracker", None)
    if tracker is None:
        tracker = OmniEnvRewardTracker(env, command_name, reward_cfg, tracked_bodies)
        env._sm_omni_reward_tracker = tracker
    return tracker


def reset_omni_reward_tracker(env, env_ids: torch.Tensor | None = None, **_) -> None:
    """Reset event hook clearing ``prev_prev_action`` and fallback ``ema_vel_err`` on episode reset."""
    tracker = getattr(env, "_sm_omni_reward_tracker", None)
    if tracker is not None:
        tracker.reset(env_ids)


def omni_reward_term_unscaled(
    env,
    term_name: str,
    command_name: str,
    reward_cfg: TrackingRewardCfg,
    tracked_bodies: tuple[str, ...],
) -> torch.Tensor:
    """Env-side RewardManager wrapper returning ``terms[term_name] / dt`` (RewardManager multiplies by ``dt``)."""
    tracker = get_omni_reward_tracker(env, command_name, reward_cfg, tracked_bodies)
    terms = tracker.evaluate()
    return terms[term_name] / reward_cfg.dt


# ---------------------------------------------------------------------- Omni-Walk V2 (free_walk) differentiable rewards


def free_walk_reward_terms(**kwargs) -> dict[str, torch.Tensor]:
    """Weighted, dt-scaled Free-Walk reward terms and their total."""
    terms, _ = free_walk_reward_with_support(**kwargs)
    return terms


def free_walk_reward_with_support(
    *,
    robot_body_pos_w: torch.Tensor,
    robot_body_quat_w: torch.Tensor,
    robot_body_lin_vel_w: torch.Tensor,
    robot_body_ang_vel_w: torch.Tensor,
    anchor_index: int,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    joint_pos: torch.Tensor,
    soft_limits: torch.Tensor,  # (29, 2) or (N, 29, 2)
    cfg: TrackingRewardCfg,
    cmd_vel: torch.Tensor,  # (..., 3) raw commanded [vx*, vy*, wz*]
    default_joint_pos: torch.Tensor | None = None,  # (29,) G1 nominal pose q0
    robot_root_pos_w: torch.Tensor | None = None,
    robot_root_quat_w: torch.Tensor | None = None,
    root_lin_vel_w: torch.Tensor | None = None,
    root_ang_vel_b: torch.Tensor | None = None,
    joint_vel: torch.Tensor | None = None,
    pd: dict[str, torch.Tensor] | None = None,
    walk_mask: torch.Tensor | None = None,
    ema_vel_err: torch.Tensor | None = None,
    prev_prev_action: torch.Tensor | None = None,
    roughness_amp: torch.Tensor | float | None = None,
    lagged_support_diff: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Free-Walk rewards and the walk-masked support difference of the reached state."""
    dt = cfg.dt
    dtype = action.dtype
    dev = action.device
    nb = robot_body_pos_w.shape[-2]

    rp_w = robot_root_pos_w if robot_root_pos_w is not None else robot_body_pos_w[..., 0, :]
    rq_w = robot_root_quat_w if robot_root_quat_w is not None else robot_body_quat_w[..., 0, :]
    rv_w = root_lin_vel_w if root_lin_vel_w is not None else robot_body_lin_vel_w[..., 0, :]
    rw_b = root_ang_vel_b if root_ang_vel_b is not None else quat_apply_inverse(rq_w, robot_body_ang_vel_w[..., 0, :])

    torso_quat = robot_body_quat_w[..., anchor_index, :]
    torso_ang_w = robot_body_ang_vel_w[..., anchor_index, :]

    action_rate = ((action - prev_action) ** 2).sum(-1)
    zeros = torch.zeros_like(action_rate)
    lead_shape = action_rate.shape

    hq_rob = heading_quat(rq_w)
    v_h = quat_apply_inverse(hq_rob, rv_w)  # (..., 3)
    wz_w = quat_apply(rq_w, rw_b)[..., 2]  # (...,)

    if walk_mask is None:
        m_walk = ((cmd_vel[..., :2].norm(dim=-1) > 0.05) | (cmd_vel[..., 2].abs() > 0.08)).to(dtype)
    else:
        m_walk = walk_mask.squeeze(-1).to(dtype) if walk_mask.dim() > action_rate.dim() else walk_mask.to(dtype)

    # 1. Velocity tracking tasks
    exy_sq = (v_h[..., 0] - cmd_vel[..., 0]) ** 2 + 1.5 * ((v_h[..., 1] - cmd_vel[..., 1]) ** 2)
    epsi = wz_w - cmd_vel[..., 2]
    r_lin_raw = 1.2 * torch.exp(-exy_sq / (0.50**2)) + 1.3 * torch.exp(-(torch.sqrt(exy_sq + 1e-4) - 0.01) / 0.12)
    r_ang_raw = 0.7 * torch.exp(-(epsi**2) / (0.80**2)) + 0.8 * torch.exp(-(torch.sqrt(epsi**2 + 1e-4) - 0.01) / 0.18)
    free_lin_vel = dt * cfg.w_free_lin_vel * r_lin_raw
    free_ang_vel = dt * cfg.w_free_ang_vel * r_ang_raw

    if ema_vel_err is None:
        e_v_now = torch.stack(
            [v_h[..., 0] - cmd_vel[..., 0], math.sqrt(1.5) * (v_h[..., 1] - cmd_vel[..., 1]), 0.5 * epsi], dim=-1
        )
        ema_used = 0.08 * e_v_now
    else:
        ema_used = ema_vel_err
    free_vel_win = -dt * abs(cfg.w_free_vel_win) * (ema_used**2).sum(-1)

    qd_sq = (joint_vel**2).sum(-1) if joint_vel is not None else zeros
    free_stand = (
        -dt
        * abs(cfg.w_free_stand)
        * (1.0 - m_walk)
        * (v_h[..., 0] ** 2 + v_h[..., 1] ** 2 + 0.5 * (wz_w**2) + 0.1 * qd_sq)
    )

    # 2. Upper-body world-frame stability
    if roughness_amp is None:
        r_amp_val: torch.Tensor | float = 0.0
        r_amp_sole: torch.Tensor | float = 0.0
    elif isinstance(roughness_amp, torch.Tensor):
        r_amp_val = roughness_amp.to(dtype=dtype, device=dev).reshape(lead_shape)
        r_amp_sole = r_amp_val[..., None, None]
    else:
        r_amp_val = float(roughness_amp)
        r_amp_sole = r_amp_val

    g0 = torch.zeros_like(rp_w)
    g0[..., 2] = -1.0
    dz_pelvis = rp_w[..., 2] - r_amp_val - float(cfg.stand_pelvis_z)
    dg_torso_sq = ((_proj_grav(torso_quat) - g0) ** 2).sum(-1)
    dg_pelvis_sq = ((_proj_grav(rq_w) - g0) ** 2).sum(-1)
    world_upright = dt * cfg.w_world_upright * (
        0.35 * torch.exp(-(dz_pelvis**2) / (0.10**2))
        + 0.45 * torch.exp(-dg_torso_sq / (0.20**2))
        + 0.25 * torch.exp(-dg_pelvis_sq / (0.20**2))
    )

    torso_ang_b = quat_apply_inverse(torso_quat, torso_ang_w)
    torso_ang_vel_xy = -dt * abs(cfg.w_torso_ang_vel_xy) * (torso_ang_b[..., 0] ** 2 + torso_ang_b[..., 1] ** 2)

    q_wy = joint_pos[..., 12]
    q_wr = joint_pos[..., 13]
    q_wp = joint_pos[..., 14]
    dq_waist_sq = (joint_vel[..., 12:15] ** 2).sum(-1) if joint_vel is not None else zeros
    waist_posture = -dt * abs(cfg.w_waist_posture) * (
        1.5 * (q_wr**2) + 1.5 * (q_wp**2) + 0.6 * (q_wy**2) + 0.05 * dq_waist_sq
    )

    if cfg.w_tilt_hinge != 0.0:
        q_world = torch.zeros_like(rq_w)
        q_world[..., 0] = 1.0
        tilt_world = tilt_error_angle(rq_w, q_world)
        tilt_hinge_term = -dt * abs(cfg.w_tilt_hinge) * (tilt_world - cfg.tilt_hinge_knee).clamp(min=0.0)
    else:
        tilt_hinge_term = zeros

    # 3. Arms & anti-hyperextension (left_elbow=18, right_elbow=25)
    elbow_q = joint_pos[..., list(_ELBOW_IDS)]
    elbow_exc = (elbow_q - float(cfg.elbow_cap_rad)).clamp(min=0.0)
    elbow_hyperext = -dt * abs(cfg.w_elbow_hyperext) * (elbow_exc**2 + 2.0 * elbow_exc).sum(-1)

    if default_joint_pos is not None:
        q0 = default_joint_pos.to(dtype=dtype, device=dev)
    elif pd is not None and "q0" in pd:
        q0 = pd["q0"].to(dtype=dtype, device=dev)
    else:
        q0 = torch.tensor(_G1_DEFAULT_Q0, dtype=dtype, device=dev)

    sh_ry_sq = ((joint_pos[..., list(_SH_ROLL_YAW_IDS)] - q0[list(_SH_ROLL_YAW_IDS)]) ** 2).sum(-1)
    wrist_sq = ((joint_pos[..., list(_WRIST_IDS)] - q0[list(_WRIST_IDS)]) ** 2).sum(-1)
    elbow_post_sq = ((elbow_q - 0.65) ** 2).sum(-1)
    sh_pitch_sq = ((joint_pos[..., list(_SH_PITCH_IDS)] - q0[list(_SH_PITCH_IDS)]) ** 2).sum(-1)
    arm_posture = -dt * abs(cfg.w_arm_posture) * (
        1.0 * sh_ry_sq + 0.8 * wrist_sq + 0.4 * elbow_post_sq + 0.08 * sh_pitch_sq
    )

    # 4. Free-gait physical shaping
    if nb > max(cfg.ankle_body_indices):
        ank_idx = list(cfg.ankle_body_indices)
    else:
        ank_idx = [0, min(1, nb - 1)]
    sole_pos_w, sole_vel_w = sole_points_fk(
        robot_body_pos_w[..., ank_idx, :],
        robot_body_quat_w[..., ank_idx, :],
        robot_body_lin_vel_w[..., ank_idx, :],
        robot_body_ang_vel_w[..., ank_idx, :],
    )  # (..., 2, 3, 3)

    c_st_fp = torch.sigmoid((0.020 + r_amp_sole - sole_pos_w[..., 2]) / 0.005)  # (..., 2, 3)
    v_sole_xy_sq = (sole_vel_w[..., :2] ** 2).sum(-1)  # (..., 2, 3)
    free_slip = -dt * (abs(cfg.w_free_slip) / 3.0) * (c_st_fp * v_sole_xy_sq).sum(dim=(-2, -1))

    c_st_f = c_st_fp.amax(dim=-1)  # (..., 2)
    c_left, c_right = c_st_f.unbind(dim=-1)
    free_flight = -dt * abs(cfg.w_free_flight) * m_walk * (1.0 - c_left) * (1.0 - c_right)
    support_diff = m_walk * (c_left - c_right)
    free_alternate_support = (
        -dt * abs(cfg.w_free_alternate_support) * support_diff * lagged_support_diff
        if lagged_support_diff is not None else zeros
    )
    z_min_f = sole_pos_w[..., 2].amin(dim=-1)  # (..., 2)
    v_center_xy = torch.sqrt((sole_vel_w[..., 1, :2] ** 2).sum(-1) + 1e-8)  # (..., 2)
    cmd_vxy = torch.sqrt(cmd_vel[..., 0] ** 2 + cmd_vel[..., 1] ** 2 + 1e-8)
    h_des = 0.06 + 0.025 * cmd_vxy  # (...,)
    clear_def = (h_des[..., None] - z_min_f).clamp(min=0.0) ** 2  # (..., 2)
    free_clear = -dt * abs(cfg.w_free_clear) * m_walk * ((1.0 - c_st_f) * v_center_xy * clear_def).sum(-1)

    base_z_vel = -dt * abs(cfg.w_base_z_vel) * (rv_w[..., 2] ** 2)

    leg_sym = (
        joint_pos[..., 2] ** 2
        + joint_pos[..., 8] ** 2
        + 0.5 * (joint_pos[..., 1] ** 2 + joint_pos[..., 7] ** 2)
    )
    leg_symmetry_reg = -dt * abs(cfg.w_leg_sym_reg) * leg_sym

    # 5. Hardware safety & 1st/2nd-order action smoothness (same scale as V1)
    lo = soft_limits[..., 0]
    hi = soft_limits[..., 1]
    out = (-(joint_pos - lo)).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
    joint_limit = -dt * abs(cfg.w_joint_limit) * out.sum(-1)

    action_rate_l2 = -dt * abs(cfg.w_action_rate) * action_rate

    if cfg.w_action_acc != 0.0 and prev_prev_action is not None:
        action_acc_l2 = -dt * abs(cfg.w_action_acc) * ((action - 2.0 * prev_action + prev_prev_action) ** 2).sum(-1)
    else:
        action_acc_l2 = zeros

    if cfg.w_joint_torque != 0.0 and pd is not None and joint_vel is not None:
        tau = pd["kp"] * (pd["q0"] + pd["scale"] * action - joint_pos) - pd["kd"] * joint_vel
        joint_torque = -dt * abs(cfg.w_joint_torque) * (pd["jw"] * (tau / pd["effort"]) ** 2).sum(-1)
    else:
        joint_torque = zeros

    if cfg.w_joint_vel_hinge != 0.0 and cfg.joint_vel_hinge_ids and joint_vel is not None:
        dq = joint_vel[..., list(cfg.joint_vel_hinge_ids)]
        if cfg.joint_vel_hinge_thrs and len(cfg.joint_vel_hinge_thrs) == len(cfg.joint_vel_hinge_ids):
            thr_t = torch.tensor(cfg.joint_vel_hinge_thrs, dtype=dq.dtype, device=dq.device)
            jv_val = ((dq.abs() - thr_t).clamp(min=0.0) ** 2).sum(-1)
        else:
            jv_val = ((dq.abs() - cfg.joint_vel_hinge_thr).clamp(min=0.0) ** 2).sum(-1)
        joint_vel_hinge = -dt * abs(cfg.w_joint_vel_hinge) * jv_val
    else:
        joint_vel_hinge = zeros

    if cfg.w_gyro_sat_hinge != 0.0:
        gyro_sat_hinge = -dt * abs(cfg.w_gyro_sat_hinge) * (((rw_b.abs() - cfg.gyro_sat_thr).clamp(min=0.0) ** 2).sum(-1))
    else:
        gyro_sat_hinge = zeros

    terms: dict[str, torch.Tensor] = {
        "free_lin_vel": free_lin_vel,
        "free_ang_vel": free_ang_vel,
        "free_vel_win": free_vel_win,
        "free_stand": free_stand,
        "world_upright": world_upright,
        "torso_ang_vel_xy": torso_ang_vel_xy,
        "waist_posture": waist_posture,
        "tilt_hinge": tilt_hinge_term,
        "elbow_hyperext": elbow_hyperext,
        "arm_posture": arm_posture,
        "free_slip": free_slip,
        "free_clear": free_clear,
        "free_flight": free_flight,
        "free_alternate_support": free_alternate_support,
        "base_z_vel": base_z_vel,
        "leg_symmetry_reg": leg_symmetry_reg,
        "joint_limit": joint_limit,
        "action_rate_l2": action_rate_l2,
        "action_acc_l2": action_acc_l2,
        "joint_torque": joint_torque,
        "joint_vel_hinge": joint_vel_hinge,
        "gyro_sat_hinge": gyro_sat_hinge,
    }
    total = terms[FREE_WALK_REWARD_NAMES[0]]
    for k in FREE_WALK_REWARD_NAMES[1:]:
        total = total + terms[k]
    terms["total"] = total
    return terms, support_diff


class FreeWalkEnvRewardTracker:
    """Single-evaluation per-step cache of ``free_walk_reward_terms`` on ``ManagerBasedRlEnv``.

    Mirrors ``OmniEnvRewardTracker`` so simulator rewards match ``AnalyticHeads.free_walk_reward`` to ``< 2e-5`` in fp32.
    """

    def __init__(self, env, command_name: str, reward_cfg: TrackingRewardCfg, tracked_bodies: tuple[str, ...]):
        self.env = env
        self.command_name = command_name
        self.reward_cfg = reward_cfg
        self.robot = env.scene["robot"]
        bnames = [nm.split("/")[-1] for nm in self.robot.body_names]
        self.tracked_body_ids = torch.tensor([bnames.index(nm) for nm in tracked_bodies], dtype=torch.long, device=env.device)
        self.anchor_index = tracked_bodies.index("torso_link") if "torso_link" in tracked_bodies else 7

        n, dev = env.num_envs, env.device
        self.prev_prev_action = torch.zeros((n, 29), dtype=torch.float32, device=dev)
        self.last_seen_prev_action = torch.zeros((n, 29), dtype=torch.float32, device=dev)
        self.ema_vel_err = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._support_history = torch.zeros((reward_cfg.free_support_lag_steps, n), device=dev)
        self._lagged_support_diff = torch.zeros(n, device=dev)
        self._cached_step: int = -1
        self._cached_terms: dict[str, torch.Tensor] | None = None

        if len(self.robot.joint_names) == 29:
            self.default_joint_pos = self.robot.data.default_joint_pos[0].detach().clone()
        else:
            from supermimic.envs.lock_waist import full_joint_constants

            self.default_joint_pos, _ = full_joint_constants(self.robot)

        from supermimic.config import EnvCfg

        ec = EnvCfg()
        self.pd = (
            joint_torque_constants(ec.joint_torque_jw, ec.joint_torque_jw_default, dev, unitree_hip_roll_effort=True)
            if reward_cfg.w_joint_torque != 0.0
            else None
        )

    @property
    def support_diff(self) -> torch.Tensor:
        """Support measured for the last completed control step, zero at episode start."""
        return self._support_history[self._cached_step % len(self._support_history)]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prev_prev_action[ids] = 0.0
        self.last_seen_prev_action[ids] = 0.0
        self.ema_vel_err[ids] = 0.0
        self._support_history[:, ids] = 0.0
        self._lagged_support_diff[ids] = 0.0

    def evaluate(self, update_state: bool = True) -> dict[str, torch.Tensor]:
        """Return the completed transition's rewards, or re-evaluate the current pose on a read-only call."""
        step_now = int(getattr(self.env, "common_step_counter", -1))
        if update_state and self._cached_terms is not None and step_now == self._cached_step and step_now >= 0:
            return self._cached_terms
        update_state = update_state and step_now > 0

        env = self.env
        robot = self.robot
        cmd = env.command_manager.get_term(self.command_name)
        origins = env.scene.env_origins  # (N, 3)

        idx = self.tracked_body_ids
        rob_pos_w = robot.data.body_link_pos_w[:, idx, :] - origins[:, None, :]
        rob_quat_w = robot.data.body_link_quat_w[:, idx, :]
        rob_lin_w = robot.data.body_link_lin_vel_w[:, idx, :]
        rob_ang_w = robot.data.body_link_ang_vel_w[:, idx, :]

        rob_root_p = robot.data.root_link_pos_w - origins
        rob_root_q = robot.data.root_link_quat_w
        rob_root_v_w = robot.data.root_link_lin_vel_w
        rob_root_w_b = robot.data.root_link_ang_vel_b

        if len(robot.joint_names) == 29:
            q_j = robot.data.joint_pos
            qd_j = robot.data.joint_vel
            soft_lim = robot.data.soft_joint_pos_limits
        else:
            from supermimic.envs.lock_waist import expand_joints, full_joint_constants, joint_slots

            slots = torch.tensor(joint_slots(robot.joint_names), dtype=torch.long, device=env.device)
            q_j = expand_joints(robot.data.joint_pos, slots, 0.0)
            qd_j = expand_joints(robot.data.joint_vel, slots, 0.0)
            _, soft_lim = full_joint_constants(robot)

        action = env.action_manager.action
        prev_action = env.action_manager.prev_action
        if update_state:
            prev_prev = self.last_seen_prev_action.clone()
            self.prev_prev_action.copy_(prev_prev)
            self.last_seen_prev_action.copy_(prev_action)
        else:
            prev_prev = self.prev_prev_action

        cmd_vel = getattr(cmd, "cmd_vel", getattr(cmd, "cmd_raw", None))
        if cmd_vel is None:
            cmd_vel = torch.zeros((env.num_envs, 3), dtype=action.dtype, device=env.device)
        walk_mask = getattr(cmd, "walk_mask", None)

        cmd_ema = getattr(cmd, "ema_vel_err", None)
        if cmd_ema is not None:
            if update_state:
                # Inside env.step(), reward_manager runs BEFORE command_manager updates cmd.ema_vel_err;
                # roll one causal EMA step on s_{t+1} to match ImagStep identically.
                alpha = float(getattr(getattr(cmd, "cfg", None), "ema_vel_alpha", 0.08))
                ev = compute_omni_vel_error_vec(rob_root_q, rob_root_v_w, rob_root_w_b, cmd_vel)
                ema_err = update_ema_vel_err(cmd_ema, ev, alpha=alpha)
            else:
                ema_err = cmd_ema
        else:
            if update_state:
                ev = compute_omni_vel_error_vec(rob_root_q, rob_root_v_w, rob_root_w_b, cmd_vel)
                self.ema_vel_err = update_ema_vel_err(self.ema_vel_err, ev)
            ema_err = self.ema_vel_err

        trib = getattr(env, "_sm_tribology", None)
        rough_amp = trib.roughness_amp if trib is not None else None

        slot = step_now % len(self._support_history)
        lagged = self._lagged_support_diff if step_now == self._cached_step else self._support_history[slot]
        terms, support_diff = free_walk_reward_with_support(
            robot_body_pos_w=rob_pos_w,
            robot_body_quat_w=rob_quat_w,
            robot_body_lin_vel_w=rob_lin_w,
            robot_body_ang_vel_w=rob_ang_w,
            anchor_index=self.anchor_index,
            action=action,
            prev_action=prev_action,
            joint_pos=q_j,
            soft_limits=soft_lim,
            cfg=self.reward_cfg,
            cmd_vel=cmd_vel,
            default_joint_pos=self.default_joint_pos,
            robot_root_pos_w=rob_root_p,
            robot_root_quat_w=rob_root_q,
            root_lin_vel_w=rob_root_v_w,
            root_ang_vel_b=rob_root_w_b,
            joint_vel=qd_j,
            pd=self.pd,
            walk_mask=walk_mask,
            ema_vel_err=ema_err,
            prev_prev_action=prev_prev,
            roughness_amp=rough_amp,
            lagged_support_diff=lagged,
        )
        if update_state:
            # Keep the lag for read-only post-forward evaluations before reusing its slot.
            self._lagged_support_diff.copy_(lagged)
            self._support_history[slot].copy_(support_diff)
            self._cached_step = step_now
            self._cached_terms = terms
        return terms


def get_free_walk_reward_tracker(
    env,
    command_name: str,
    reward_cfg: TrackingRewardCfg,
    tracked_bodies: tuple[str, ...],
) -> FreeWalkEnvRewardTracker:
    tracker = getattr(env, "_sm_free_walk_reward_tracker", None)
    if tracker is None:
        tracker = FreeWalkEnvRewardTracker(env, command_name, reward_cfg, tracked_bodies)
        env._sm_free_walk_reward_tracker = tracker
    return tracker


def reset_free_walk_reward_tracker(env, env_ids: torch.Tensor | None = None, **_) -> None:
    """Clear action, velocity-error and support history for the resetting robots."""
    tracker = getattr(env, "_sm_free_walk_reward_tracker", None)
    if tracker is not None:
        tracker.reset(env_ids)


def free_walk_reward_term_unscaled(
    env,
    term_name: str,
    command_name: str,
    reward_cfg: TrackingRewardCfg,
    tracked_bodies: tuple[str, ...],
) -> torch.Tensor:
    """Env-side RewardManager wrapper returning ``terms[term_name] / dt`` (RewardManager multiplies by ``dt``)."""
    tracker = get_free_walk_reward_tracker(env, command_name, reward_cfg, tracked_bodies)
    terms = tracker.evaluate()
    return terms[term_name] / reward_cfg.dt


# ---------------------------------------------------------------------- Discrete Footstep-Walk differentiable rewards


def _smooth_cap_pos(x: torch.Tensor, cap: float) -> torch.Tensor:
    """C^1-smooth upper saturation for non-negative penalty terms (Audit §2 P0 #4).

    Exact identity on ``[0, 0.5 * cap]``; smoothly approaches ``cap`` via ``tanh`` above ``0.5 * cap``
    so runaway imagined trajectories cannot explode gradients or Critic targets.
    """
    half = 0.5 * float(cap)
    excess = (x - half).clamp(min=0.0)
    return torch.where(x <= half, x, half + half * torch.tanh(excess / half))


def _footstep_xy_kernel(e_xy_sq: torch.Tensor) -> torch.Tensor:
    """Tri-scale wide Gaussian (0.45 m) + medium Gaussian (0.22 m) + fine Charbonnier (0.06 m), peak 3.0 at 0."""
    eps_ch = 1.0e-5
    return (
        0.6 * torch.exp(-e_xy_sq / (0.45**2))
        + 0.6 * torch.exp(-e_xy_sq / (0.22**2))
        + 1.8 * torch.exp(-(torch.sqrt(e_xy_sq + eps_ch) - math.sqrt(eps_ch)) / 0.06)
    )


def _footstep_zyaw_kernel(dz: torch.Tensor, chord_sq: torch.Tensor) -> torch.Tensor:
    """Landing Z + chordal-yaw Gaussian kernel, peak 1.5 at zero error."""
    return 0.6 * torch.exp(-(dz**2) / (0.035**2)) + 0.9 * torch.exp(-chord_sq / (0.20**2))


def footstep_walk_reward_terms(
    *,
    robot_body_pos_w: torch.Tensor,
    robot_body_quat_w: torch.Tensor,
    robot_body_lin_vel_w: torch.Tensor,
    robot_body_ang_vel_w: torch.Tensor,
    anchor_index: int,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    joint_pos: torch.Tensor,
    soft_limits: torch.Tensor,
    cfg: TrackingRewardCfg,
    mode: torch.Tensor,
    p0_w: torch.Tensor,
    psi0_w: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    phi: torch.Tensor,
    p2_w: torch.Tensor | None = None,
    stop_flag_2: torch.Tensor | None = None,
    t2_dur: torch.Tensor | None = None,
    stop_flag_1: torch.Tensor | None = None,
    t1_dur: torch.Tensor | None = None,
    default_joint_pos: torch.Tensor | None = None,
    robot_root_pos_w: torch.Tensor | None = None,
    robot_root_quat_w: torch.Tensor | None = None,
    root_lin_vel_w: torch.Tensor | None = None,
    root_ang_vel_b: torch.Tensor | None = None,
    joint_vel: torch.Tensor | None = None,
    pd: dict[str, torch.Tensor] | None = None,
    prev_prev_action: torch.Tensor | None = None,
    roughness_amp: torch.Tensor | float | None = None,
) -> dict[str, torch.Tensor]:
    """23 smooth C^infinity / C^1 differentiable reward terms for discrete footstep whole-body control.

    Includes Wave 1 + Wave 2 fixes from ``docs/FOOTSTEP_WALK_AUDIT.md``:
      * C^1 upper saturation caps on quadratic velocity penalties (P0 #4);
      * Tighter ``w_land_swing = sigmoid((phi - 0.90) / 0.03)``, level ``(z_heel - z_toe)^2``, stronger clearance (P0 #7);
      * Midpoint closing-step DCM via ``stop_flag_1`` + 3D-LIPM phase-interpolated ``xi*(phi)`` (P0 #8 & P1 #6);
      * Anti-saturation wide-tail ``sigma=0.45 m`` XY kernel + gentle mid-swing XY guidance (P1 #2);
      * Parity-scaled & strictly L/R-symmetric ``DS-stop`` scoring (P1 #4);
      * ``footstep_free_flight``, stance Z+contact anchor, and 50% contact-gated late-swing landing (P1 #5);
      * Late-swing gated 3-keypoint vertical ``soft_touchdown`` without duplicate XY slip (P1 #7);
      * Lightweight no-AMP lower-body/heading regularization: ``footstep_pelvis_yaw`` & ``footstep_leg_posture`` (§7.2).
    """
    dt = cfg.dt
    dtype = action.dtype
    dev = action.device
    nb = robot_body_pos_w.shape[-2]

    rp_w = robot_root_pos_w if robot_root_pos_w is not None else robot_body_pos_w[..., 0, :]
    rq_w = robot_root_quat_w if robot_root_quat_w is not None else robot_body_quat_w[..., 0, :]
    rv_w = root_lin_vel_w if root_lin_vel_w is not None else robot_body_lin_vel_w[..., 0, :]
    rw_b = root_ang_vel_b if root_ang_vel_b is not None else quat_apply_inverse(rq_w, robot_body_ang_vel_w[..., 0, :])

    torso_quat = robot_body_quat_w[..., anchor_index, :]
    torso_ang_w = robot_body_ang_vel_w[..., anchor_index, :]

    action_rate = ((action - prev_action) ** 2).sum(-1)
    zeros = torch.zeros_like(action_rate)
    lead_shape = action_rate.shape

    hq_rob = heading_quat(rq_w)
    v_h = quat_apply_inverse(hq_rob, rv_w)
    wz_w = quat_apply(rq_w, rw_b)[..., 2]

    if roughness_amp is None:
        r_amp_val: torch.Tensor | float = 0.0
        r_amp_sole: torch.Tensor | float = 0.0
    elif isinstance(roughness_amp, torch.Tensor):
        r_amp_val = roughness_amp.to(dtype=dtype, device=dev).reshape(lead_shape)
        r_amp_sole = r_amp_val[..., None, None]
    else:
        r_amp_val = float(roughness_amp)
        r_amp_sole = r_amp_val

    if nb > max(cfg.ankle_body_indices):
        ank_idx = list(cfg.ankle_body_indices)
    else:
        ank_idx = [0, min(1, nb - 1)]

    ank_pos = robot_body_pos_w[..., ank_idx, :]  # (..., 2, 3)
    ank_quat = robot_body_quat_w[..., ank_idx, :]  # (..., 2, 4)
    ank_lin = robot_body_lin_vel_w[..., ank_idx, :]
    ank_ang = robot_body_ang_vel_w[..., ank_idx, :]
    sole_pos_w, sole_vel_w = sole_points_fk(ank_pos, ank_quat, ank_lin, ank_ang)  # (..., 2, 3, 3)

    # Smooth algebraic foot & pelvis heading cos/sin (zero atan2 / wrap_to_pi branch cut, guarded at ±90° pitch)
    qn_ank = ank_quat / ank_quat.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    qw, qx, qy, qz = qn_ank.unbind(-1)
    sy_ank = 2.0 * (qw * qz + qx * qy)
    cy_ank = 1.0 - 2.0 * (qy * qy + qz * qz)
    inv_ank = torch.rsqrt(cy_ank * cy_ank + sy_ank * sy_ank + 1.0e-8)
    cos_ank = cy_ank * inv_ank  # (..., 2)
    sin_ank = sy_ank * inv_ank  # (..., 2)

    qn_root = rq_w / rq_w.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    rw, rx, ry, rz = qn_root.unbind(-1)
    sy_root = 2.0 * (rw * rz + rx * ry)
    cy_root = 1.0 - 2.0 * (ry * ry + rz * rz)
    inv_root = torch.rsqrt(cy_root * cy_root + sy_root * sy_root + 1.0e-8)
    cos_root = cy_root * inv_root
    sin_root = sy_root * inv_root

    # 3-point soft sole contact probability c_soft in (0, 1)
    c_soft_fp = torch.sigmoid((0.020 + r_amp_sole - sole_pos_w[..., 2]) / 0.005)  # (..., 2, 3)
    c_soft_f = c_soft_fp.amax(dim=-1)  # (..., 2)
    c_soft_l, c_soft_r = c_soft_f[..., 0], c_soft_f[..., 1]

    mode_l = mode.to(dtype=torch.long)
    is_l_sw = mode_l == 0
    is_ds = mode_l == 2
    m_ds = is_ds.to(dtype)
    m_swing = (~is_ds).to(dtype)

    # Per-foot poses: L=index 0, R=index 1. In DS-stop canonical contract, p0_w=L* and p1_w=R*.
    sole_pos_l, sole_pos_r = sole_pos_w[..., 0, :, :], sole_pos_w[..., 1, :, :]  # (..., 3, 3)
    sole_vel_l, sole_vel_r = sole_vel_w[..., 0, :, :], sole_vel_w[..., 1, :, :]  # (..., 3, 3)
    p_l_ctr = sole_pos_l[..., 1, :]
    p_r_ctr = sole_pos_r[..., 1, :]
    cos_l, sin_l = cos_ank[..., 0], sin_ank[..., 0]
    cos_r, sin_r = cos_ank[..., 1], sin_ank[..., 1]

    # Active swing foot (L when mode==0; R when mode==1) and stance foot (R when mode==0; L when mode==1)
    sole_act = torch.where(is_l_sw[..., None, None], sole_pos_l, sole_pos_r)
    vel_act = torch.where(is_l_sw[..., None, None], sole_vel_l, sole_vel_r)
    p_act_ctr = torch.where(is_l_sw[..., None], p_l_ctr, p_r_ctr)
    p_st_ctr = torch.where(is_l_sw[..., None], p_r_ctr, p_l_ctr)
    cos_act = torch.where(is_l_sw, cos_l, cos_r)
    sin_act = torch.where(is_l_sw, sin_l, sin_r)
    cos_st = torch.where(is_l_sw, cos_r, cos_l)
    sin_st = torch.where(is_l_sw, sin_r, sin_l)
    c_soft_act = torch.where(is_l_sw, c_soft_l, c_soft_r)
    c_soft_st = torch.where(is_l_sw, c_soft_r, c_soft_l)

    c0_t, s0_t = torch.cos(psi0_w), torch.sin(psi0_w)
    c1_t, s1_t = torch.cos(psi1_w), torch.sin(psi1_w)
    z0_target = p0_w[..., 2] + r_amp_val
    z1_target = p1_w[..., 2] + r_amp_val

    # 1. Phase-gated & 50% contact-gated landing XY + Z/chordal-yaw reward.
    # Tightened swing gate (center=0.90, scale=0.03) kills early phi=0.70 touchdown hacking (P0 #7).
    # DS-stop uses parity-scaled w_land_ds (~0.12, matching mean w_land_swing=0.101) with exact L/R symmetry (P1 #4).
    phi_c = phi.clamp(0.0, 1.0)
    w_land_swing = torch.sigmoid((phi - 0.90) / 0.03)
    w_land_ds = float(cfg.footstep_ds_land_scale)

    land_gate_act = 0.5 + 0.5 * c_soft_act
    land_gate_l = 0.5 + 0.5 * c_soft_l
    land_gate_r = 0.5 + 0.5 * c_soft_r

    e_act_xy_sq = ((p_act_ctr[..., :2] - p1_w[..., :2]) ** 2).sum(-1)
    e_l_xy_sq = ((p_l_ctr[..., :2] - p0_w[..., :2]) ** 2).sum(-1)
    e_r_xy_sq = ((p_r_ctr[..., :2] - p1_w[..., :2]) ** 2).sum(-1)

    # Gentle mid-swing wide-Gaussian XY guidance (no Z pull, prevents gradient saturation for e > 0.22 m, P1 #2)
    w_mid_xy = 0.12 * (1.0 - w_land_swing) * torch.sigmoid((phi - 0.35) / 0.10)
    r_xy_swing = w_land_swing * land_gate_act * _footstep_xy_kernel(e_act_xy_sq) + w_mid_xy * torch.exp(
        -e_act_xy_sq / (0.45**2)
    )
    r_xy_ds = w_land_ds * 0.5 * (
        land_gate_l * _footstep_xy_kernel(e_l_xy_sq) + land_gate_r * _footstep_xy_kernel(e_r_xy_sq)
    )
    footstep_landing_xy = dt * cfg.w_footstep_xy * torch.where(is_ds, r_xy_ds, r_xy_swing)

    dz_act = p_act_ctr[..., 2] - z1_target
    dz_l = p_l_ctr[..., 2] - z0_target
    dz_r = p_r_ctr[..., 2] - z1_target
    chord_act_sq = 2.0 * (1.0 - (cos_act * c1_t + sin_act * s1_t)).clamp(min=0.0)
    chord_l_sq = 2.0 * (1.0 - (cos_l * c0_t + sin_l * s0_t)).clamp(min=0.0)
    chord_r_sq = 2.0 * (1.0 - (cos_r * c1_t + sin_r * s1_t)).clamp(min=0.0)

    r_zyaw_swing = w_land_swing * land_gate_act * _footstep_zyaw_kernel(dz_act, chord_act_sq)
    r_zyaw_ds = w_land_ds * 0.5 * (
        land_gate_l * _footstep_zyaw_kernel(dz_l, chord_l_sq)
        + land_gate_r * _footstep_zyaw_kernel(dz_r, chord_r_sq)
    )
    footstep_landing_z_yaw = dt * cfg.w_footstep_zyaw * torch.where(is_ds, r_zyaw_ds, r_zyaw_swing)

    # 2. Stance-foot XY/yaw/Z+contact anchor & phase-interpolated 3D-LIPM DCM tracking (P0 #8, P1 #4, P1 #5, P1 #6).
    # Note: omega_0 uses stand_pelvis_z to stay 100% consistent with compute_e_step_priv and pelvis CoM proxy.
    e_st_xy_sq = ((p_st_ctr[..., :2] - p0_w[..., :2]) ** 2).sum(-1)
    dz_st = p_st_ctr[..., 2] - z0_target
    chord_st_sq = 2.0 * (1.0 - (cos_st * c0_t + sin_st * s0_t)).clamp(min=0.0)

    omega_0 = math.sqrt(9.81 / max(float(cfg.stand_pelvis_z), 0.20))
    xi_dcm_xy = rp_w[..., :2] + rv_w[..., :2] / omega_0
    p_cap_mid = 0.5 * (p0_w[..., :2] + p1_w[..., :2])
    is_mid = is_ds if stop_flag_1 is None else (is_ds | (stop_flag_1 > 0.5))
    if p2_w is not None and t2_dur is not None:
        sf2 = torch.zeros_like(phi) if stop_flag_2 is None else stop_flag_2
        p_end_stop = 0.5 * (p1_w[..., :2] + p2_w[..., :2])
        p_end = torch.where((sf2 > 0.5).unsqueeze(-1), p_end_stop, p2_w[..., :2])
        p_cap_step = p1_w[..., :2] + torch.exp(-omega_0 * t2_dur.clamp(min=0.10)).unsqueeze(-1) * (
            p_end - p1_w[..., :2]
        )
    else:
        p_cap_step = p1_w[..., :2]
    p_cap_end_xy = torch.where(is_mid.unsqueeze(-1), p_cap_mid, p_cap_step)

    # Phase-interpolate target DCM xi*(phi) along the exact 3D-LIPM divergent trajectory during swing
    t1_eff = 0.42 if t1_dur is None else t1_dur.clamp(min=0.30)
    t_rem_dcm = (1.0 - phi_c) * t1_eff
    xi_swing_xy = p0_w[..., :2] + torch.exp(-omega_0 * t_rem_dcm).unsqueeze(-1) * (p_cap_end_xy - p0_w[..., :2])
    xi_tgt_xy = torch.where(is_ds.unsqueeze(-1), p_cap_mid, xi_swing_xy)
    e_dcm_sq = ((xi_dcm_xy - xi_tgt_xy) ** 2).sum(-1)
    # Tighter DS-stop DCM sigma (0.15 m < 0.24 m nominal stance width) vs swing sigma (0.28 m)
    sigma_dcm_sq = torch.where(is_ds, torch.full_like(phi, 0.15**2), torch.full_like(phi, 0.28**2))
    r_dcm = 0.40 * torch.exp(-e_dcm_sq / sigma_dcm_sq)

    r_st_swing = (
        0.35 * torch.exp(-e_st_xy_sq / (0.12**2))
        + 0.20 * torch.exp(-chord_st_sq / (0.20**2))
        + 0.25 * c_soft_st * torch.exp(-(dz_st**2) / (0.030**2))
        + r_dcm
    )
    r_st_ds = (
        0.35 * 0.5 * (torch.exp(-e_l_xy_sq / (0.12**2)) + torch.exp(-e_r_xy_sq / (0.12**2)))
        + 0.20 * 0.5 * (torch.exp(-chord_l_sq / (0.20**2)) + torch.exp(-chord_r_sq / (0.20**2)))
        + 0.25
        * 0.5
        * (
            c_soft_l * torch.exp(-(dz_l**2) / (0.030**2))
            + c_soft_r * torch.exp(-(dz_r**2) / (0.030**2))
        )
        + r_dcm
    )
    footstep_stance_anchor = dt * cfg.w_footstep_stance * torch.where(is_ds, r_st_ds, r_st_swing)

    # 3. Sinusoidal 6.5 cm swing-foot clearance shaping (effective peak ~-1.06/s at w=-250, P0 #7, C^1 capped P0 #4)
    z_floor_interp = (1.0 - phi_c) * p0_w[..., 2] + phi_c * p1_w[..., 2] + r_amp_val
    z_des_sw = z_floor_interp + 0.065 * (torch.sin(math.pi * phi_c) ** 2)
    z_min_act = sole_act[..., 2].amin(dim=-1)
    under_clear = _smooth_cap_pos((z_des_sw - z_min_act).clamp(min=0.0) ** 2, 0.06)
    over_clear = _smooth_cap_pos((p_act_ctr[..., 2] - (z_des_sw + 0.045)).clamp(min=0.0) ** 2, 0.06)
    footstep_swing_clearance = -dt * abs(cfg.w_footstep_clear) * m_swing * (under_clear + 0.25 * over_clear)

    # 4. Late-swing gated 3-point vertical soft-touchdown & pitch-only flat-sole alignment (P0 #7, P1 #4, P1 #7)
    # No duplicate horizontal scuff penalty (covered by footstep_stance_slip); flat_heel_toe uses (z_heel - z_toe)^2
    # so airborne feet are leveled without being pulled downward prematurely.
    w_td_phase = torch.sigmoid((phi - 0.55) / 0.05)
    c_soft_act_fp = torch.where(is_l_sw[..., None], c_soft_fp[..., 0, :], c_soft_fp[..., 1, :])  # (..., 3)
    vz_impact_fp = _smooth_cap_pos((-vel_act[..., :, 2] - 0.15).clamp(min=0.0) ** 2, 16.0)
    vz_impact = (c_soft_act_fp * vz_impact_fp).mean(dim=-1)

    flat_l = _smooth_cap_pos((sole_pos_l[..., 0, 2] - sole_pos_l[..., 2, 2]) ** 2, 0.25)
    flat_r = _smooth_cap_pos((sole_pos_r[..., 0, 2] - sole_pos_r[..., 2, 2]) ** 2, 0.25)
    flat_act = torch.where(is_l_sw, flat_l, flat_r)
    flat_term = torch.where(is_ds, w_land_ds * 0.5 * (flat_l + flat_r), w_land_swing * flat_act)
    footstep_soft_touchdown = -dt * abs(cfg.w_footstep_touchdown) * (m_swing * w_td_phase * vz_impact + flat_term)

    # 5. 3-point lever-arm stance sole anti-slip penalty (strictly L/R symmetric in DS-stop, C^1 capped)
    v_sole_xy_sq = _smooth_cap_pos((sole_vel_w[..., :2] ** 2).sum(-1), 16.0)  # (..., 2, 3)
    gate_l = torch.where(is_ds, torch.ones_like(m_ds), torch.where(is_l_sw, w_land_swing, torch.ones_like(m_ds)))
    gate_r = torch.where(is_ds, torch.ones_like(m_ds), torch.where(is_l_sw, torch.ones_like(m_ds), w_land_swing))
    stance_gate = torch.stack([gate_l, gate_r], dim=-1).unsqueeze(-1)  # (..., 2, 1)
    footstep_stance_slip = -dt * (abs(cfg.w_footstep_slip) / 3.0) * (stance_gate * c_soft_fp * v_sole_xy_sq).sum(dim=(-2, -1))

    # 6. Double-support stop stillness (C^1 capped)
    qd_sq = (joint_vel**2).sum(-1) if joint_vel is not None else zeros
    ds_vel_pen = _smooth_cap_pos(v_h[..., 0] ** 2 + v_h[..., 1] ** 2 + 0.5 * (wz_w**2) + 0.08 * qd_sq, 25.0)
    footstep_ds_stand = -dt * abs(cfg.w_footstep_ds_stand) * m_ds * ds_vel_pen

    # 7. Anti-flight (double-airborne) penalty (Audit §3.2 P1 #5, §7.2)
    footstep_free_flight = -dt * abs(cfg.w_footstep_flight) * (1.0 - c_soft_l) * (1.0 - c_soft_r)

    # 8. Lightweight Tier-A no-AMP pelvis yaw & lower-body posture regularization (Audit §7.2)
    # Circular mean of (psi0_w, psi1_w) avoids +-pi wrap bugs and is strictly L/R symmetric.
    cm_raw = c0_t + c1_t
    sm_raw = s0_t + s1_t
    inv_cm = torch.rsqrt(cm_raw * cm_raw + sm_raw * sm_raw + 1.0e-8)
    c_mid_t, s_mid_t = cm_raw * inv_cm, sm_raw * inv_cm
    chord_pelv_sq = 2.0 * (1.0 - (cos_root * c_mid_t + sin_root * s_mid_t)).clamp(min=0.0)
    footstep_pelvis_yaw = -dt * abs(cfg.w_footstep_pelvis_yaw) * chord_pelv_sq

    if default_joint_pos is not None:
        q0 = default_joint_pos.to(dtype=dtype, device=dev)
    elif pd is not None and "q0" in pd:
        q0 = pd["q0"].to(dtype=dtype, device=dev)
    else:
        q0 = torch.tensor(_G1_DEFAULT_Q0, dtype=dtype, device=dev)

    # Mild hip_roll (1,7), hip_yaw (2,8), ankle_roll (5,11) reg + anti-straight-knee hinge (q_knee < 0.15 rad,
    # keeping legs clear of stance_estimator's Jacobian singularity near q_knee = 0.05 rad).
    leg_roll_yaw_sq = (
        0.5 * ((joint_pos[..., 1] - q0[1]) ** 2 + (joint_pos[..., 7] - q0[7]) ** 2)
        + 1.0 * ((joint_pos[..., 2] - q0[2]) ** 2 + (joint_pos[..., 8] - q0[8]) ** 2)
        + 0.5 * ((joint_pos[..., 5] - q0[5]) ** 2 + (joint_pos[..., 11] - q0[11]) ** 2)
    )
    knee_lock_sq = (0.15 - joint_pos[..., 3]).clamp(min=0.0) ** 2 + (0.15 - joint_pos[..., 9]).clamp(min=0.0) ** 2
    footstep_leg_posture = -dt * abs(cfg.w_footstep_leg_posture) * (
        _smooth_cap_pos(leg_roll_yaw_sq, 20.0) + 25.0 * _smooth_cap_pos(knee_lock_sq, 4.0)
    )

    # 9. Upper-body world-frame posture & hardware safety hinges (quadratic velocity terms C^1 capped)
    g0 = torch.zeros_like(rp_w)
    g0[..., 2] = -1.0
    dz_pelvis = rp_w[..., 2] - r_amp_val - float(cfg.stand_pelvis_z)
    dg_torso_sq = ((_proj_grav(torso_quat) - g0) ** 2).sum(-1)
    dg_pelvis_sq = ((_proj_grav(rq_w) - g0) ** 2).sum(-1)
    world_upright = dt * cfg.w_world_upright * (
        0.35 * torch.exp(-(dz_pelvis**2) / (0.10**2))
        + 0.45 * torch.exp(-dg_torso_sq / (0.20**2))
        + 0.25 * torch.exp(-dg_pelvis_sq / (0.20**2))
    )

    torso_ang_b = quat_apply_inverse(torso_quat, torso_ang_w)
    torso_ang_vel_xy = (
        -dt * abs(cfg.w_torso_ang_vel_xy) * _smooth_cap_pos(torso_ang_b[..., 0] ** 2 + torso_ang_b[..., 1] ** 2, 40.0)
    )

    q_wy, q_wr, q_wp = joint_pos[..., 12], joint_pos[..., 13], joint_pos[..., 14]
    dq_waist_sq = _smooth_cap_pos((joint_vel[..., 12:15] ** 2).sum(-1), 100.0) if joint_vel is not None else zeros
    waist_posture = -dt * abs(cfg.w_waist_posture) * (
        _smooth_cap_pos(1.5 * (q_wr**2) + 1.5 * (q_wp**2) + 0.6 * (q_wy**2), 20.0) + 0.05 * dq_waist_sq
    )

    if cfg.w_tilt_hinge != 0.0:
        q_world = torch.zeros_like(rq_w)
        q_world[..., 0] = 1.0
        tilt_world = tilt_error_angle(rq_w, q_world)
        tilt_hinge_term = -dt * abs(cfg.w_tilt_hinge) * (tilt_world - cfg.tilt_hinge_knee).clamp(min=0.0)
    else:
        tilt_hinge_term = zeros

    elbow_q = joint_pos[..., list(_ELBOW_IDS)]
    elbow_exc = (elbow_q - float(cfg.elbow_cap_rad)).clamp(min=0.0)
    elbow_hyperext = -dt * abs(cfg.w_elbow_hyperext) * _smooth_cap_pos((elbow_exc**2 + 2.0 * elbow_exc).sum(-1), 12.0)

    sh_ry_sq = ((joint_pos[..., list(_SH_ROLL_YAW_IDS)] - q0[list(_SH_ROLL_YAW_IDS)]) ** 2).sum(-1)
    wrist_sq = ((joint_pos[..., list(_WRIST_IDS)] - q0[list(_WRIST_IDS)]) ** 2).sum(-1)
    elbow_post_sq = ((elbow_q - 0.65) ** 2).sum(-1)
    sh_pitch_sq = ((joint_pos[..., list(_SH_PITCH_IDS)] - q0[list(_SH_PITCH_IDS)]) ** 2).sum(-1)
    arm_posture = -dt * abs(cfg.w_arm_posture) * _smooth_cap_pos(
        1.0 * sh_ry_sq + 0.8 * wrist_sq + 0.4 * elbow_post_sq + 0.08 * sh_pitch_sq, 40.0
    )

    base_z_vel = -dt * abs(cfg.w_base_z_vel) * _smooth_cap_pos(rv_w[..., 2] ** 2, 16.0)

    lo = soft_limits[..., 0]
    hi = soft_limits[..., 1]
    out = (-(joint_pos - lo)).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
    joint_limit = -dt * abs(cfg.w_joint_limit) * _smooth_cap_pos(out.sum(-1), 20.0)

    action_rate_l2 = -dt * abs(cfg.w_action_rate) * _smooth_cap_pos(action_rate, 120.0)

    if cfg.w_action_acc != 0.0 and prev_prev_action is not None:
        action_acc_l2 = (
            -dt
            * abs(cfg.w_action_acc)
            * _smooth_cap_pos(((action - 2.0 * prev_action + prev_prev_action) ** 2).sum(-1), 200.0)
        )
    else:
        action_acc_l2 = zeros

    if cfg.w_joint_torque != 0.0 and pd is not None and joint_vel is not None:
        tau = pd["kp"] * (pd["q0"] + pd["scale"] * action - joint_pos) - pd["kd"] * joint_vel
        joint_torque = -dt * abs(cfg.w_joint_torque) * _smooth_cap_pos((pd["jw"] * (tau / pd["effort"]) ** 2).sum(-1), 80.0)
    else:
        joint_torque = zeros

    if cfg.w_joint_vel_hinge != 0.0 and cfg.joint_vel_hinge_ids and joint_vel is not None:
        dq = joint_vel[..., list(cfg.joint_vel_hinge_ids)]
        if cfg.joint_vel_hinge_thrs and len(cfg.joint_vel_hinge_thrs) == len(cfg.joint_vel_hinge_ids):
            thr_t = torch.tensor(cfg.joint_vel_hinge_thrs, dtype=dq.dtype, device=dq.device)
            jv_val = ((dq.abs() - thr_t).clamp(min=0.0) ** 2).sum(-1)
        else:
            jv_val = ((dq.abs() - cfg.joint_vel_hinge_thr).clamp(min=0.0) ** 2).sum(-1)
        joint_vel_hinge = -dt * abs(cfg.w_joint_vel_hinge) * _smooth_cap_pos(jv_val, 80.0)
    else:
        joint_vel_hinge = zeros

    if cfg.w_gyro_sat_hinge != 0.0:
        gyro_val = ((rw_b.abs() - cfg.gyro_sat_thr).clamp(min=0.0) ** 2).sum(-1)
        gyro_sat_hinge = -dt * abs(cfg.w_gyro_sat_hinge) * _smooth_cap_pos(gyro_val, 80.0)
    else:
        gyro_sat_hinge = zeros

    terms: dict[str, torch.Tensor] = {
        "footstep_landing_xy": footstep_landing_xy,
        "footstep_landing_z_yaw": footstep_landing_z_yaw,
        "footstep_stance_anchor": footstep_stance_anchor,
        "footstep_swing_clearance": footstep_swing_clearance,
        "footstep_soft_touchdown": footstep_soft_touchdown,
        "footstep_stance_slip": footstep_stance_slip,
        "footstep_ds_stand": footstep_ds_stand,
        "footstep_free_flight": footstep_free_flight,
        "footstep_pelvis_yaw": footstep_pelvis_yaw,
        "footstep_leg_posture": footstep_leg_posture,
        "world_upright": world_upright,
        "torso_ang_vel_xy": torso_ang_vel_xy,
        "waist_posture": waist_posture,
        "tilt_hinge": tilt_hinge_term,
        "elbow_hyperext": elbow_hyperext,
        "arm_posture": arm_posture,
        "base_z_vel": base_z_vel,
        "joint_limit": joint_limit,
        "action_rate_l2": action_rate_l2,
        "action_acc_l2": action_acc_l2,
        "joint_torque": joint_torque,
        "joint_vel_hinge": joint_vel_hinge,
        "gyro_sat_hinge": gyro_sat_hinge,
    }
    total = terms[FOOTSTEP_WALK_REWARD_NAMES[0]]
    for k in FOOTSTEP_WALK_REWARD_NAMES[1:]:
        total = total + terms[k]
    if cfg.w_locked_action != 0.0 and cfg.locked_action_ids:
        locked_act_sq = (action[..., list(cfg.locked_action_ids)] ** 2).sum(-1)
        locked_action_term = -dt * abs(cfg.w_locked_action) * _smooth_cap_pos(locked_act_sq, 40.0)
        terms["locked_action_l2"] = locked_action_term
        total = total + locked_action_term
    terms["total"] = total
    return terms


class FootstepEnvRewardTracker:
    """Single-evaluation per-step cache of ``footstep_walk_reward_terms`` on ``ManagerBasedRlEnv``."""

    def __init__(self, env, command_name: str, reward_cfg: TrackingRewardCfg, tracked_bodies: tuple[str, ...]):
        self.env = env
        self.command_name = command_name
        self.reward_cfg = reward_cfg
        self.robot = env.scene["robot"]
        bnames = [nm.split("/")[-1] for nm in self.robot.body_names]
        self.tracked_body_ids = torch.tensor([bnames.index(nm) for nm in tracked_bodies], dtype=torch.long, device=env.device)
        self.anchor_index = tracked_bodies.index("torso_link") if "torso_link" in tracked_bodies else 7

        n, dev = env.num_envs, env.device
        self.prev_prev_action = torch.zeros((n, 29), dtype=torch.float32, device=dev)
        self.last_seen_prev_action = torch.zeros((n, 29), dtype=torch.float32, device=dev)
        self._cached_step: int = -1
        self._cached_terms: dict[str, torch.Tensor] | None = None

        if len(self.robot.joint_names) == 29:
            self.default_joint_pos = self.robot.data.default_joint_pos[0].detach().clone()
        else:
            from supermimic.envs.lock_waist import full_joint_constants

            self.default_joint_pos, _ = full_joint_constants(self.robot)

        from supermimic.config import EnvCfg

        ec = EnvCfg()
        self.pd = (
            joint_torque_constants(ec.joint_torque_jw, ec.joint_torque_jw_default, dev, unitree_hip_roll_effort=True)
            if reward_cfg.w_joint_torque != 0.0
            else None
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prev_prev_action[ids] = 0.0
        self.last_seen_prev_action[ids] = 0.0

    def evaluate(self, update_state: bool = True) -> dict[str, torch.Tensor]:
        step_now = int(getattr(self.env, "common_step_counter", -1))
        if update_state and self._cached_terms is not None and step_now == self._cached_step and step_now >= 0:
            return self._cached_terms
        update_state = update_state and step_now > 0

        env = self.env
        robot = self.robot
        cmd = env.command_manager.get_term(self.command_name)
        origins = env.scene.env_origins

        idx = self.tracked_body_ids
        rob_pos_w = robot.data.body_link_pos_w[:, idx, :] - origins[:, None, :]
        rob_quat_w = robot.data.body_link_quat_w[:, idx, :]
        rob_lin_w = robot.data.body_link_lin_vel_w[:, idx, :]
        rob_ang_w = robot.data.body_link_ang_vel_w[:, idx, :]

        rob_root_p = robot.data.root_link_pos_w - origins
        rob_root_q = robot.data.root_link_quat_w
        rob_root_v_w = robot.data.root_link_lin_vel_w
        rob_root_w_b = robot.data.root_link_ang_vel_b

        if len(robot.joint_names) == 29:
            q_j = robot.data.joint_pos
            qd_j = robot.data.joint_vel
            soft_lim = robot.data.soft_joint_pos_limits
        else:
            from supermimic.envs.lock_waist import expand_joints, full_joint_constants, joint_slots

            slots = torch.tensor(joint_slots(robot.joint_names), dtype=torch.long, device=env.device)
            q_j = expand_joints(robot.data.joint_pos, slots, 0.0)
            qd_j = expand_joints(robot.data.joint_vel, slots, 0.0)
            _, soft_lim = full_joint_constants(robot)

        action = env.action_manager.action
        prev_action = env.action_manager.prev_action
        if update_state:
            prev_prev = self.last_seen_prev_action.clone()
            self.prev_prev_action.copy_(prev_prev)
            self.last_seen_prev_action.copy_(prev_action)
        else:
            prev_prev = self.prev_prev_action

        trib = getattr(env, "_sm_tribology", None)
        rough_amp = trib.roughness_amp if trib is not None else None
        st = cmd.current_step_targets()

        terms = footstep_walk_reward_terms(
            robot_body_pos_w=rob_pos_w,
            robot_body_quat_w=rob_quat_w,
            robot_body_lin_vel_w=rob_lin_w,
            robot_body_ang_vel_w=rob_ang_w,
            anchor_index=self.anchor_index,
            action=action,
            prev_action=prev_action,
            joint_pos=q_j,
            soft_limits=soft_lim,
            cfg=self.reward_cfg,
            mode=st.mode,
            p0_w=st.p0_w,
            psi0_w=st.psi0_w,
            p1_w=st.p1_w,
            psi1_w=st.psi1_w,
            phi=st.phi,
            p2_w=st.p2_w,
            stop_flag_2=st.stop_flag_2,
            t2_dur=st.t2_dur,
            stop_flag_1=st.stop_flag_1,
            t1_dur=st.t1_dur,
            default_joint_pos=self.default_joint_pos,
            robot_root_pos_w=rob_root_p,
            robot_root_quat_w=rob_root_q,
            root_lin_vel_w=rob_root_v_w,
            root_ang_vel_b=rob_root_w_b,
            joint_vel=qd_j,
            pd=self.pd,
            prev_prev_action=prev_prev,
            roughness_amp=rough_amp,
        )
        if update_state:
            self._cached_step = step_now
            self._cached_terms = terms
        return terms


def get_footstep_walk_reward_tracker(
    env,
    command_name: str,
    reward_cfg: TrackingRewardCfg,
    tracked_bodies: tuple[str, ...],
) -> FootstepEnvRewardTracker:
    tracker = getattr(env, "_sm_footstep_walk_reward_tracker", None)
    if tracker is None:
        tracker = FootstepEnvRewardTracker(env, command_name, reward_cfg, tracked_bodies)
        env._sm_footstep_walk_reward_tracker = tracker
    return tracker


def reset_footstep_walk_reward_tracker(env, env_ids: torch.Tensor | None = None, **_) -> None:
    tracker = getattr(env, "_sm_footstep_walk_reward_tracker", None)
    if tracker is not None:
        tracker.reset(env_ids)


def footstep_walk_reward_term_unscaled(
    env,
    term_name: str,
    command_name: str,
    reward_cfg: TrackingRewardCfg,
    tracked_bodies: tuple[str, ...],
) -> torch.Tensor:
    tracker = get_footstep_walk_reward_tracker(env, command_name, reward_cfg, tracked_bodies)
    terms = tracker.evaluate()
    return terms[term_name] / reward_cfg.dt
