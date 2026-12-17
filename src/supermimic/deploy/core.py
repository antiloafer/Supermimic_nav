"""Hardware-agnostic policy runtime: the one code path shared by sim2sim and the real-robot runner.

Depends only on numpy (+ onnxruntime for inference; scipy only when local QP footstep planning is active)
so it runs in the robot-side venv without torch/mjlab.

Supports two modes:
  1. Legacy clip-tracking mode (``Clip``, ``obs_history=10`` -> 930-D, ``goal=680-D``);
  2. Discrete 17-D Footstep-Walk mode (``FootstepGoalSource``, ``obs_history=15`` -> 1395-D,
     ``goal=17-D`` ``g_step`` in gravity-leveled ``F_stance`` with zero body velocity variable,
     integrating ``StanceStateEstimator`` + 1 kHz dorsal-foot IMU ZUPT/tilt/yaw-slip compensation +
     ``EgoPathFootstepPlanner`` / ``HierarchicalFootstepPlanner`` / ``HybridFootstepPlanner`` +
     ``phi > 0.65/0.70`` mid-swing target lock/freeze).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np

from supermimic.deploy.stance_estimator import (
    _BODY_POS_T,
    _BODY_ROT_T,
    _JNT_AXIS_CODE,
    _SOLE_CX,
    _SOLE_CZ,
    FOOT_LEFT,
    FOOT_RIGHT,
    GRAVITY,
    MODE_DS_STOP,
    MODE_L_SWING,
    MODE_R_SWING,
    StanceEstimate,
    StanceEstimatorCfg,
    StanceStateEstimator,
    _quat_to_rot9,
    compensate_u1_slip,
    compute_static_leg_torque_np,
)
from supermimic.planner.types import (
    G1_NOMINAL_STANCE_WIDTH,
    G1_V_SWING_MAX,
    DynamicObstacleTube,
    FootstepPlan,
    FootstepTarget,
    MidSwingTargetLock,
    clamp_g_step_u1_bounds_np,
    decode_g_step_np,
    encode_g_step_local_np,
    encode_g_step_np,
    local_to_world_pose_np,
    parse_foot,
    parse_mode,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

HISTORY = 10
OMNI_HISTORY = 15
FUTURE = 10
NUM_JOINTS = 29
GOAL_FEAT_DIM = 68
FOOTSTEP_GOAL_DIM = 17
CONTACT_XI_DIM = 6
# Canonical 12-DoF leg joint ordering matching LandabilityHead / StepOutcomeBuffer / G1 29-DoF [:12].
G1_LEG_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
# (name, dim) of the policy observation terms, in training order.
OBS_TERMS = (("joint_pos", 29), ("joint_vel", 29), ("base_ang_vel", 3), ("projected_gravity", 3), ("actions", 29))


def quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q) v for a unit quaternion (w, x, y, z)."""
    w, xyz = q_wxyz[..., 0:1], q_wxyz[..., 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q)^T v for a unit quaternion (w, x, y, z)."""
    w, xyz = q_wxyz[..., 0:1], q_wxyz[..., 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    g = np.zeros_like(q[..., :3])
    g[..., 2] = -1.0
    return quat_rotate_inverse(q, g)


def world_yaw_rate(quat_wxyz: np.ndarray, gyro_b: np.ndarray) -> float:
    """World-vertical yaw rate ``(R(q) gyro_b)_z`` [rad/s], decoupled from body pitch/roll."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 0.5:
        return float(gyro_b[2])
    return float(quat_rotate(q / n, np.asarray(gyro_b, dtype=np.float64))[2])


def _normalize_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.size < 4:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q4 = q[:4]
    n = float(np.linalg.norm(q4))
    if not np.isfinite(n) or n <= 0.5:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q4 / n


def _is_valid_npz_arg(path: str | Path | None) -> bool:
    if path is None:
        return False
    if isinstance(path, Path):
        s = str(path).strip()
    else:
        s = str(path).strip()
    return bool(s) and s.lower() not in ("none", "null")


def _coerce_xi_contact_6(xi: Any) -> np.ndarray | None:
    if xi is None:
        return None
    try:
        arr = np.asarray(xi, dtype=np.float32).reshape(-1)
    except Exception:  # noqa: BLE001
        return None
    if arr.size < CONTACT_XI_DIM:
        return None
    out = arr[:CONTACT_XI_DIM]
    if not bool(np.all(np.isfinite(out))):
        return None
    return out.astype(np.float32, copy=True)


def _extract_policy_xi_contact(policy: Any) -> np.ndarray | None:
    """Opportunistically read 6-D contact context from a policy object if exposed; never raises."""
    if policy is None:
        return None
    try:
        for attr in ("last_xi_contact", "last_xi_contact_hat"):
            val = getattr(policy, attr, None)
            if val is not None:
                coerced = _coerce_xi_contact_6(val)
                if coerced is not None:
                    return coerced
        aux = getattr(policy, "aux_contact_head", None)
        if aux is not None:
            for attr in ("last_xi_contact", "last_xi_contact_hat", "last_output"):
                val = getattr(aux, attr, None)
                if val is not None:
                    coerced = _coerce_xi_contact_6(val)
                    if coerced is not None:
                        return coerced
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_leg_joint_indices(joint_names: list[str] | tuple[str, ...]) -> tuple[np.ndarray, bool]:
    """Map canonical 12-DoF ``G1_LEG_JOINT_NAMES`` into ``DeployConfig.joint_names``."""
    name_to_idx = {str(name): idx for idx, name in enumerate(joint_names)}
    found = [n for n in G1_LEG_JOINT_NAMES if n in name_to_idx]
    if len(found) == len(G1_LEG_JOINT_NAMES):
        indices = np.array([name_to_idx[n] for n in G1_LEG_JOINT_NAMES], dtype=np.intp)
        is_contiguous = bool(np.array_equal(indices, np.arange(len(G1_LEG_JOINT_NAMES), dtype=np.intp)))
        return indices, is_contiguous
    if len(found) == 0 and len(joint_names) >= len(G1_LEG_JOINT_NAMES):
        # Synthetic unit-test configs using generic joint names (e.g. "j0".."j28").
        return np.arange(len(G1_LEG_JOINT_NAMES), dtype=np.intp), True
    missing = [n for n in G1_LEG_JOINT_NAMES if n not in name_to_idx]
    raise ValueError(
        f"DeployConfig.joint_names is missing canonical G1 leg joints required for LandabilityHead: {missing}"
    )


def _pelvis_pose_in_stance_fast(
    q_legs: np.ndarray,
    quat_wxyz: np.ndarray,
    stance_foot: int,
) -> tuple[np.ndarray, float]:
    """Exact 6-joint scalar FK for pelvis pose ``(pos_local(3), yaw_local)`` in gravity-leveled ``F_stance``.

    Matches ``step_outcome_buffer.build_landability_snapshot`` and ``g1_leg_fk_np`` to ``< 1e-15``
    in float64 at ~7 microseconds per call (zero torch/mjlab/mujoco).
    """
    qw = float(quat_wxyz[0])
    qx = float(quat_wxyz[1])
    qy = float(quat_wxyz[2])
    qz = float(quat_wxyz[3])
    qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qn > 1e-8:
        inv_qn = 1.0 / qn
        qw *= inv_qn
        qx *= inv_qn
        qy *= inv_qn
        qz *= inv_qn
    else:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0

    # Tilt-only pelvis rotation R_tilt_p = R_z(-psi_pelvis) @ R(quat_pelvis) (pelvis heading == 0).
    psi_p = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    hp = -0.5 * psi_p
    ch, sh = math.cos(hp), math.sin(hp)
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot9(
        ch * qw - sh * qz,
        ch * qx - sh * qy,
        ch * qy + sh * qx,
        ch * qz + sh * qw,
    )

    px = 0.0
    py = 0.0
    pz = 0.0
    base_b = 1 if stance_foot == FOOT_LEFT else 7
    base_j = 0 if stance_foot == FOOT_LEFT else 6
    _cos = math.cos
    _sin = math.sin
    b_pos = _BODY_POS_T
    b_rot = _BODY_ROT_T
    ax_code = _JNT_AXIS_CODE

    for k in range(6):
        bi = base_b + k
        ox, oy, oz = b_pos[bi]
        px += r00 * ox + r01 * oy + r02 * oz
        py += r10 * ox + r11 * oy + r12 * oz
        pz += r20 * ox + r21 * oy + r22 * oz

        br = b_rot[bi]
        if br is not None:
            b00, b01, b02, b10, b11, b12, b20, b21, b22 = br
            m00 = r00 * b00 + r01 * b10 + r02 * b20
            m01 = r00 * b01 + r01 * b11 + r02 * b21
            m02 = r00 * b02 + r01 * b12 + r02 * b22
            m10 = r10 * b00 + r11 * b10 + r12 * b20
            m11 = r10 * b01 + r11 * b11 + r12 * b21
            m12 = r10 * b02 + r11 * b12 + r12 * b22
            m20 = r20 * b00 + r21 * b10 + r22 * b20
            m21 = r20 * b01 + r21 * b11 + r22 * b21
            m22 = r20 * b02 + r21 * b12 + r22 * b22
        else:
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = r00, r01, r02, r10, r11, r12, r20, r21, r22

        ang = float(q_legs[base_j + k])
        c = _cos(ang)
        s = _sin(ang)
        ac = ax_code[bi]
        if ac == 0:  # X axis
            r00, r10, r20 = m00, m10, m20
            r01 = m01 * c + m02 * s
            r11 = m11 * c + m12 * s
            r21 = m21 * c + m22 * s
            r02 = -m01 * s + m02 * c
            r12 = -m11 * s + m12 * c
            r22 = -m21 * s + m22 * c
        elif ac == 1:  # Y axis
            r01, r11, r21 = m01, m11, m21
            r00 = m00 * c - m02 * s
            r10 = m10 * c - m12 * s
            r20 = m20 * c - m22 * s
            r02 = m00 * s + m02 * c
            r12 = m10 * s + m12 * c
            r22 = m20 * s + m22 * c
        else:  # Z axis
            r02, r12, r22 = m02, m12, m22
            r00 = m00 * c + m01 * s
            r10 = m10 * c + m11 * s
            r20 = m20 * c + m21 * s
            r01 = -m00 * s + m01 * c
            r11 = -m10 * s + m11 * c
            r21 = -m20 * s + m21 * c

    sx = px + r00 * _SOLE_CX + r02 * _SOLE_CZ
    sy = py + r10 * _SOLE_CX + r12 * _SOLE_CZ
    sz = pz + r20 * _SOLE_CX + r22 * _SOLE_CZ
    psi_st = math.atan2(r10, r00)
    cs = math.cos(psi_st)
    ss = math.sin(psi_st)
    pel_x = -(cs * sx + ss * sy)
    pel_y = -(-ss * sx + cs * sy)
    pel_z = -sz
    pel_yaw = math.atan2(-ss, cs)
    return np.array([pel_x, pel_y, pel_z], dtype=np.float64), pel_yaw


class FootstepGoalSource:
    """Pure-NumPy online ``goal[17]`` (``g_step``) generator for ``footstep_walk``.

    Zero ``torch`` / ``mjlab`` dependency. Integrates:
      * ``StanceStateEstimator`` (500 Hz ``tau_est`` momentum observer + optional 1 kHz left/right
        dorsal-foot 6-axis MEMS IMU ZUPT, ground-tilt horizon leveling ``R_tilt_foot``, and real-time
        stance yaw-slip integration ``dpsi_slip``);
      * ``HierarchicalFootstepPlanner`` (hybrid ``FAST-LIO2`` / ``<=1.5 m`` D435i visual anchor +
        Anytime Spatiotemporal A* + 4-step DCM-DCBF Convex QP + 2-step Capture-Stop fallback),
        opt-in ``HybridFootstepPlanner`` (SE(2) path resampler + multimodal ``NumpyFootstepSampler``
        + ``NumpyLandabilityHead`` mode ranking + ``DCMFootstepQP`` -> A* -> Capture-Stop chain), OR
        ``EgoPathFootstepPlanner`` (thin ego-vision teacher + lazy DualESDF + analytic guardrail when
        ``hybrid_teacher_npz`` is set and ``ego_planner_mode='thin'``);
      * Deterministic Sim2Sim gate-test support via direct external 17-D ``g_step`` injection or
        scripted ``FootstepTarget`` queues;
      * Mid-swing shrinking reachability box (``phi <= 0.65``), zero-drift ``phi > 0.65`` lock of
        ``(u_1, T_1, stop_1)``, real-time dorsal-IMU yaw-slip counter-rotation ``u_1 <- R_z(-dpsi_slip) u_1``,
        and hardware-level strict ``u_1`` freeze for ``phi > 0.70``.
    """

    def __init__(
        self,
        cfg: DeployConfig,
        stand_joint_pos: np.ndarray | None = None,
        stand_height: float = 0.757,
        estimator: StanceStateEstimator | None = None,
        estimator_cfg: StanceEstimatorCfg | None = None,
        planner: Any | None = None,
        *,
        enable_slip_compensation: bool = True,
        enable_mid_swing_lock: bool = True,
        phi_retarget_max: float = 0.65,
        phi_freeze_hard: float = 0.70,
        v_swing_max: float = G1_V_SWING_MAX,
        default_step_duration: float = 0.42,
        initial_stance_foot: int = FOOT_LEFT,
        initial_stance_pos_xy: tuple[float, float] = (0.0, 0.12),
        initial_stance_yaw: float = 0.0,
        require_contact_for_switch: bool = True,
        max_late_touchdown_s: float = 0.12,
        clamp_dz: bool = True,
        async_astar: bool = False,
        ds_dwell_min_s: float = 0.15,
        name: str = "footstep_walk",
        use_hybrid_planner: bool = False,
        hybrid_sampler_npz: str | Path | None = None,
        hybrid_teacher_npz: str | Path | None = None,
        hybrid_landability_npz: str | Path | None = None,
        hybrid_planner_cfg: Any | None = None,
        ego_planner_mode: str = "thin",
        xi_contact_prior: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.name = name
        self.stand_joint_pos = (
            cfg.default_joint_pos.copy()
            if stand_joint_pos is None
            else np.asarray(stand_joint_pos, dtype=np.float64).copy()
        )
        self.stand_height = float(stand_height)
        self.proj_grav_upright = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        self.estimator = estimator if estimator is not None else StanceStateEstimator(estimator_cfg)
        self.planner = planner
        self.enable_slip_compensation = bool(enable_slip_compensation)
        self.enable_mid_swing_lock = bool(enable_mid_swing_lock)
        self.phi_retarget_max = float(phi_retarget_max)
        self.phi_freeze_hard = float(phi_freeze_hard)
        self.v_swing_max = float(v_swing_max)
        self.default_step_duration = float(np.clip(default_step_duration, 0.30, 0.55))
        self.initial_stance_foot = int(parse_foot(initial_stance_foot))
        self.initial_stance_pos_xy = (float(initial_stance_pos_xy[0]), float(initial_stance_pos_xy[1]))
        self.initial_stance_yaw = float(initial_stance_yaw)
        self.require_contact_for_switch = bool(require_contact_for_switch)
        self.max_late_touchdown_s = float(max(0.0, max_late_touchdown_s))
        self.clamp_dz = bool(clamp_dz)
        self.async_astar = bool(async_astar)
        self.ds_dwell_min_s = float(max(0.0, ds_dwell_min_s))

        if ego_planner_mode not in ("thin", "legacy"):
            raise ValueError(f"ego_planner_mode must be 'thin' or 'legacy', got {ego_planner_mode!r}")
        self.ego_planner_mode: str = str(ego_planner_mode)
        self.hybrid_sampler_npz = hybrid_sampler_npz
        self.hybrid_teacher_npz = hybrid_teacher_npz
        self.hybrid_landability_npz = hybrid_landability_npz
        self.hybrid_planner_cfg = hybrid_planner_cfg
        self.use_hybrid_planner = bool(
            use_hybrid_planner
            or _is_valid_npz_arg(hybrid_sampler_npz)
            or _is_valid_npz_arg(hybrid_teacher_npz)
            or _is_valid_npz_arg(hybrid_landability_npz)
            or hybrid_planner_cfg is not None
        )
        self._neutral_xi_contact = np.zeros(CONTACT_XI_DIM, dtype=np.float32)
        if xi_contact_prior is not None:
            raw_prior = np.asarray(xi_contact_prior, dtype=np.float32).reshape(-1)
            if raw_prior.size != CONTACT_XI_DIM or not bool(np.all(np.isfinite(raw_prior))):
                raise ValueError(
                    f"xi_contact_prior must be a finite {CONTACT_XI_DIM}-D vector, got shape {raw_prior.shape}."
                )
            self.xi_contact_prior: np.ndarray | None = raw_prior.astype(np.float32, copy=True)
        else:
            self.xi_contact_prior = None

        self._leg_joint_indices, self._leg_indices_contiguous = _resolve_leg_joint_indices(cfg.joint_names)

        self.target_lock = MidSwingTargetLock(
            phi_retarget_max=self.phi_retarget_max,
            phi_freeze_hard=self.phi_freeze_hard,
            v_swing_max=self.v_swing_max,
        )
        if self.planner is None and self.use_hybrid_planner:
            self.planner = self._build_hybrid_planner()
        self.reset()

    @classmethod
    def from_stand_pose(
        cls,
        cfg: DeployConfig,
        stand_joint_pos: np.ndarray | None = None,
        height: float = 0.757,
        **kwargs: Any,
    ) -> FootstepGoalSource:
        return cls(cfg=cfg, stand_joint_pos=stand_joint_pos, stand_height=height, **kwargs)

    def _build_hybrid_planner(self, *, force_no_sampler: bool = False) -> Any:
        land_arg = None if force_no_sampler else self.hybrid_landability_npz
        if not force_no_sampler and _is_valid_npz_arg(self.hybrid_teacher_npz) and self.ego_planner_mode == "thin":
            from supermimic.planner.ego_path_planner import EgoPathFootstepPlanner

            thin_kwargs: dict[str, Any] = {}
            if self.hybrid_planner_cfg is None:
                thin_kwargs["v_swing_max"] = self.v_swing_max
                thin_kwargs["phi_retarget_max"] = self.phi_retarget_max
                thin_kwargs["phi_freeze_hard"] = self.phi_freeze_hard
            return EgoPathFootstepPlanner.from_npz(
                teacher_npz=self.hybrid_teacher_npz,
                landability_npz=land_arg if _is_valid_npz_arg(land_arg) else None,
                cfg=self.hybrid_planner_cfg,
                **thin_kwargs,
            )

        from supermimic.planner.hybrid_planner import HybridFootstepPlanner

        sampler_arg = None if force_no_sampler else self.hybrid_sampler_npz
        kwargs: dict[str, Any] = {}
        if self.hybrid_planner_cfg is None:
            kwargs["async_astar"] = self.async_astar
            kwargs["v_swing_max"] = self.v_swing_max
            kwargs["phi_retarget_max"] = self.phi_retarget_max
            kwargs["phi_freeze_hard"] = self.phi_freeze_hard
        elif self.async_astar:
            kwargs["async_astar"] = True
        if force_no_sampler or (not _is_valid_npz_arg(sampler_arg) and self.hybrid_planner_cfg is None):
            kwargs["use_sampler"] = False
        return HybridFootstepPlanner.from_npz(
            sampler_npz=sampler_arg,
            teacher_npz=self.hybrid_teacher_npz if not force_no_sampler else None,
            landability_npz=land_arg,
            cfg=self.hybrid_planner_cfg,
            **kwargs,
        )

    def _ensure_planner(self) -> Any:
        if self.planner is None:
            if self.use_hybrid_planner:
                self.planner = self._build_hybrid_planner()
            else:
                from supermimic.planner.dcm_dcbf_qp import HierarchicalFootstepPlanner

                self.planner = HierarchicalFootstepPlanner(
                    v_swing_max=self.v_swing_max,
                    pos_stop_tol=0.035,
                    yaw_stop_tol=math.radians(4.0),
                    async_astar=self.async_astar,
                )
        return self.planner

    def _ensure_path_planner(self) -> Any:
        if self.planner is None:
            self.planner = self._build_hybrid_planner(force_no_sampler=(not self.use_hybrid_planner))
        if not hasattr(self.planner, "set_path"):
            raise TypeError(
                f"Configured planner {type(self.planner).__name__} does not support set_path(); "
                "pass a HybridFootstepPlanner / PathFollowingAStarPlanner or set use_hybrid_planner=True."
            )
        return self.planner

    @staticmethod
    def _planner_accepts_hybrid_state(planner: Any) -> bool:
        return bool(getattr(planner, "accepts_hybrid_state", False))

    def _default_xi_contact(self) -> np.ndarray:
        return self.xi_contact_prior if self.xi_contact_prior is not None else self._neutral_xi_contact

    def _resolve_xi_contact(self, xi_contact_hat: np.ndarray | None) -> np.ndarray:
        coerced = _coerce_xi_contact_6(xi_contact_hat)
        if coerced is not None:
            return coerced
        return self._default_xi_contact()

    def _extract_leg_state(self, q_arr: np.ndarray, dq_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._leg_indices_contiguous:
            return q_arr[:12], dq_arr[:12]
        return q_arr[self._leg_joint_indices], dq_arr[self._leg_joint_indices]

    def stop(self) -> None:
        """Stop any background A* planning worker thread cleanly."""
        if self.planner is not None:
            if hasattr(self.planner, "stop"):
                self.planner.stop()
            elif hasattr(self.planner, "close"):
                self.planner.close()

    def close(self) -> None:
        """Alias for ``stop()`` for deterministic teardown."""
        if self.planner is not None:
            if hasattr(self.planner, "close"):
                self.planner.close()
            elif hasattr(self.planner, "stop"):
                self.planner.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _finalize_g_step(self, g: np.ndarray) -> np.ndarray:
        """Optionally zero ``dz1`` (``g[5]``) and ``dz2`` (``g[13]``) for flat/micro-rough safety."""
        out = np.asarray(g, dtype=np.float64).reshape(FOOTSTEP_GOAL_DIM).copy()
        if self.clamp_dz:
            out[5] = 0.0
            out[13] = 0.0
        self.last_g_step = out
        return out.astype(np.float32)

    @staticmethod
    def _rel_right_in_left(est: StanceEstimate) -> tuple[np.ndarray, float]:
        """Express Right sole pose in canonical ``MODE_DS_STOP`` Left stance frame ``F_L``."""
        if est.stance_foot == FOOT_LEFT:
            return est.swing_pos_in_stance.copy(), float(est.swing_yaw_in_stance)
        dp, dpsi = world_to_local_pose_np(
            est.right_sole_pos_odom,
            est.right_yaw_odom,
            est.left_sole_pos_odom,
            est.left_yaw_odom,
        )
        return dp, float(dpsi)

    @property
    def num_frames(self) -> int:
        return 1_000_000_000  # continuous open-ended locomotion stream

    @property
    def joint_pos(self) -> np.ndarray:
        return np.repeat(self.stand_joint_pos[None, :], 2, axis=0)

    @property
    def proj_grav(self) -> np.ndarray:
        return np.repeat(self.proj_grav_upright[None, :], 2, axis=0)

    def reset(
        self,
        *,
        stance_foot: int | None = None,
        stance_pos_xy: tuple[float, float] | None = None,
        stance_yaw: float | None = None,
        keep_goal: bool = True,
    ) -> None:
        st_foot = self.initial_stance_foot if stance_foot is None else int(parse_foot(stance_foot))
        st_xy = self.initial_stance_pos_xy if stance_pos_xy is None else (float(stance_pos_xy[0]), float(stance_pos_xy[1]))
        st_yaw = self.initial_stance_yaw if stance_yaw is None else float(stance_yaw)

        self.estimator.reset(stance_foot=st_foot, stance_pos_xy=st_xy, stance_yaw=st_yaw)
        self.target_lock.reset()

        self.t_now: float = 0.0
        self.active_mode: int = MODE_DS_STOP
        self.phi: float = 1.0
        self.current_step_dur: float = self.default_step_duration
        self.current_ds_dur: float = 0.05
        self._ds_rem: float = 0.0
        self._ds_dwell_active: bool = False
        self._late_td_wait_s: float = 0.0
        self._pending_next_mode: int | None = None
        self.step_id: int = 0
        self._ds_hold_steps: int = 0

        self._u1_hard_lock: np.ndarray | None = None
        self._u1_td_lock: np.ndarray | None = None
        self._u1_locked_stop1: bool = False
        self._ext_nominal_u1: np.ndarray | None = None
        self._t1_hard_lock: float = self.default_step_duration
        self._slip_at_planner_lock: float = 0.0
        self._ext_prev_mode: int | None = None
        self._ext_prev_phi: float = 0.0
        self._estimator_updated_this_tick: bool = False
        self._last_fk_step_delta: tuple[np.ndarray, float] | None = None
        self._prev_est_stance_foot: int = st_foot
        self._prev_est_stance_pos: np.ndarray = np.array([st_xy[0], st_xy[1], 0.0], dtype=np.float64)
        self._prev_est_stance_yaw: float = st_yaw

        self._stop_requested: bool = False
        self._stop_capture_planned: bool = False
        self.last_plan: FootstepPlan | None = None
        self.last_g_step: np.ndarray = self._canonical_ds_stop_g_step()
        self.last_xi_contact_hat: np.ndarray = self._default_xi_contact().copy()

        if not keep_goal:
            self._has_finite_goal = False
            self._has_path = False
            self._scripted_queue = []
            self._external_g_step = None
            self._external_in_touchdown_frame = True
            if self.planner is not None and hasattr(self.planner, "reset"):
                self.planner.reset()
        else:
            if not hasattr(self, "_has_finite_goal"):
                self._has_finite_goal: bool = False
            if not hasattr(self, "_has_path"):
                self._has_path: bool = False
            if not hasattr(self, "_scripted_queue"):
                self._scripted_queue: list[FootstepTarget] = []
            if not hasattr(self, "_external_g_step"):
                self._external_g_step: np.ndarray | None = None
                self._external_in_touchdown_frame: bool = True
            if self.planner is not None:
                if hasattr(self.planner, "reset_runtime_state"):
                    self.planner.reset_runtime_state()
                else:
                    if hasattr(self.planner, "target_lock"):
                        self.planner.target_lock.reset()
                    if hasattr(self.planner, "_cached_astar_steps"):
                        self.planner._cached_astar_steps = []
                    if hasattr(self.planner, "_last_astar_time"):
                        self.planner._last_astar_time = -1e9
                    if hasattr(self.planner, "_last_stance_foot"):
                        self.planner._last_stance_foot = None
                    if hasattr(self.planner, "_in_ds_stop"):
                        self.planner._in_ds_stop = False

    @staticmethod
    def _canonical_ds_stop_g_step(right_in_left_pos: np.ndarray | None = None, right_in_left_yaw: float = 0.0) -> np.ndarray:
        u1_p = np.array([0.0, -G1_NOMINAL_STANCE_WIDTH, 0.0], dtype=np.float64) if right_in_left_pos is None else np.asarray(right_in_left_pos, dtype=np.float64)
        return encode_g_step_local_np(
            MODE_DS_STOP,
            u1_p,
            float(right_in_left_yaw),
            phi=1.0,
            T_1=0.0,
            T_rem=0.0,
        )

    def _has_active_path(self) -> bool:
        return bool(self._has_path or (self.planner is not None and getattr(self.planner, "path", None) is not None))

    @property
    def last_estimate(self) -> StanceEstimate | None:
        return self.estimator.last_estimate

    @property
    def in_ds_stop(self) -> bool:
        return self.active_mode == MODE_DS_STOP

    @property
    def stopping(self) -> bool:
        planner_stop = bool(self.planner is not None and getattr(self.planner, "_stop_req", False))
        return bool(self._stop_requested or self._has_finite_goal or self._has_active_path() or planner_stop)

    @property
    def stop_done(self) -> bool:
        return bool(self.stopping and self.active_mode == MODE_DS_STOP and self._ds_hold_steps >= 1)

    @property
    def goal_reached(self) -> bool:
        """True once an active finite goal or terminal ``SE2Path`` has converged to ``MODE_DS_STOP``."""
        path_terminal = bool(
            self._has_active_path() and (self.planner is None or getattr(self.planner, "_path_is_terminal", True))
        )
        return bool(
            (self._has_finite_goal or path_terminal)
            and not self._stop_requested
            and self.active_mode == MODE_DS_STOP
            and self._ds_hold_steps >= 1
        )

    @property
    def path_done(self) -> bool:
        """True once an active SE(2) path has converged to terminal ``MODE_DS_STOP``."""
        return bool(
            self._has_active_path()
            and not self._stop_requested
            and self.active_mode == MODE_DS_STOP
            and self._ds_hold_steps >= 1
        )

    @property
    def last_planner_diagnostics(self) -> Any | None:
        """Most recent per-step diagnostics object from a hybrid planner, if available."""
        if self.planner is not None and hasattr(self.planner, "last_diagnostics"):
            return self.planner.last_diagnostics
        if self.last_plan is not None and hasattr(self.last_plan, "diagnostics"):
            return self.last_plan.diagnostics
        return None

    @property
    def nominal_yaw_rate(self) -> float:
        """Expected world-vertical yaw rate [rad/s] of the active footstep for spin-out safety checks."""
        if self.active_mode == MODE_DS_STOP:
            return 0.0
        dpsi1 = math.atan2(float(self.last_g_step[7]), float(self.last_g_step[6]))
        t1 = max(self.current_step_dur, 0.30)
        return float(np.clip(dpsi1 / t1, -1.80, 1.80))

    # ------------------------------------------------------------------ Sensor & Planner Hooks

    def ingest_foot_imu(
        self,
        foot: int,
        gyro: np.ndarray,
        acc: np.ndarray,
        *,
        dt: float = 0.001,
        t_rx: float | None = None,
        timestamp_ns: int = 0,
        seq: int | None = None,
        valid: bool = True,
    ) -> None:
        """Ingest one 1 kHz dorsal-foot 6-axis MEMS IMU reading (``0=left``, ``1=right``)."""
        self.estimator.ingest_foot_imu(
            foot,
            gyro,
            acc,
            dt=dt,
            t_rx=t_rx,
            timestamp_ns=timestamp_ns,
            seq=seq,
            valid=valid,
        )

    def level_in_stance(self, vec_in_foot: np.ndarray) -> np.ndarray:
        """Project a raw stance-foot vector onto the dorsal-IMU horizon-leveled ``F_stance`` plane."""
        v = np.asarray(vec_in_foot, dtype=np.float64)
        est = self.estimator.last_estimate
        if est is None:
            return v.copy()
        return est.r_tilt_stance @ v

    def _default_pelvis_acc(self, quat_wxyz: np.ndarray) -> np.ndarray:
        qn = np.asarray(quat_wxyz, dtype=np.float64)
        norm = float(np.linalg.norm(qn))
        q_unit = qn / norm if np.isfinite(norm) and norm > 0.5 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return -GRAVITY * projected_gravity(q_unit)

    def _nominal_equilibrium_tau(self, q: np.ndarray, quat_wxyz: np.ndarray, mode: int) -> np.ndarray:
        """Fallback static leg support torque when ``tau_est`` is omitted in pure kinematic tests."""
        qn = np.asarray(quat_wxyz, dtype=np.float64)
        norm = float(np.linalg.norm(qn))
        q_unit = qn / norm if np.isfinite(norm) and norm > 0.5 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        mg = 33.341142 * GRAVITY
        if mode == MODE_L_SWING:
            f_l = np.zeros(3, dtype=np.float64)
            f_r = np.array([0.0, 0.0, mg], dtype=np.float64)
        elif mode == MODE_R_SWING:
            f_l = np.array([0.0, 0.0, mg], dtype=np.float64)
            f_r = np.zeros(3, dtype=np.float64)
        else:
            f_l = np.array([0.0, 0.0, 0.5 * mg], dtype=np.float64)
            f_r = np.array([0.0, 0.0, 0.5 * mg], dtype=np.float64)
        return compute_static_leg_torque_np(q[:12], f_l, f_r, root_quat=q_unit)

    def update_estimator(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau_est: np.ndarray | None = None,
        quat_wxyz: np.ndarray | None = None,
        gyro_b: np.ndarray | None = None,
        acc_b: np.ndarray | None = None,
        *,
        dt: float | None = None,
        t_now: float | None = None,
        mode: int | None = None,
        phi: float | None = None,
        q_target: np.ndarray | None = None,
        left_foot_imu: Any = None,
        right_foot_imu: Any = None,
        allow_stance_switch: bool = True,
    ) -> StanceEstimate:
        """Explicit 500 Hz / 50 Hz estimator update; records stance-switch FK deltas for blind-spot anchoring."""
        dt_eff = self.cfg.control_dt if dt is None else float(dt)
        t_now_eff = time.monotonic() if t_now is None else float(t_now)
        quat_eff = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if quat_wxyz is None else np.asarray(quat_wxyz, dtype=np.float64)
        gyro_eff = np.zeros(3, dtype=np.float64) if gyro_b is None else np.asarray(gyro_b, dtype=np.float64)
        acc_eff = self._default_pelvis_acc(quat_eff) if acc_b is None else np.asarray(acc_b, dtype=np.float64)
        mode_eff = self.active_mode if mode is None else int(mode)
        phi_eff = self.phi if phi is None else float(phi)

        tau_eff = tau_est
        if tau_eff is None and q_target is None:
            tau_eff = self._nominal_equilibrium_tau(np.asarray(q, dtype=np.float64), quat_eff, mode_eff)

        prev_foot = self.estimator.stance_foot
        prev_pos = self.estimator.stance_pos_odom.copy()
        prev_yaw = float(self.estimator.stance_yaw_odom)

        est = self.estimator.update(
            q,
            dq,
            tau_est=tau_eff,
            quat_wxyz=quat_eff,
            gyro_b=gyro_eff,
            acc_b=acc_eff,
            dt=dt_eff,
            t_now=t_now_eff,
            mode=mode_eff,
            phi=phi_eff,
            q_target=q_target,
            kp_leg=self.cfg.kp[:12],
            kd_leg=self.cfg.kd[:12],
            left_foot_imu=left_foot_imu,
            right_foot_imu=right_foot_imu,
            allow_stance_switch=allow_stance_switch,
        )
        if est.stance_foot != prev_foot:
            dp_loc, dpsi_loc = world_to_local_pose_np(
                est.stance_pos_odom,
                est.stance_yaw_odom,
                prev_pos,
                prev_yaw,
            )
            self._last_fk_step_delta = (dp_loc, float(dpsi_loc))
        self._prev_est_stance_foot = est.stance_foot
        self._prev_est_stance_pos = est.stance_pos_odom.copy()
        self._prev_est_stance_yaw = est.stance_yaw_odom
        self._estimator_updated_this_tick = True
        return est

    def set_manipulation_goal(
        self,
        obj_pos_xy: np.ndarray,
        obj_yaw: float,
        approach_pos_xy: np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Configure a manipulation object target for closed-loop hierarchical footstep planning."""
        planner = self._ensure_planner()
        res = planner.set_manipulation_goal(obj_pos_xy, obj_yaw, approach_pos_xy=approach_pos_xy, **kwargs)
        self._scripted_queue = []
        self._external_g_step = None
        self._last_fk_step_delta = None
        self._has_finite_goal = True
        self._has_path = False
        self._stop_requested = False
        self._stop_capture_planned = False
        self._ds_hold_steps = 0
        self._u1_td_lock = None
        self._u1_locked_stop1 = False
        return res

    def set_terminal_stance(
        self,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
    ) -> None:
        """Directly set dual-foot terminal stance ``(p_L*, psi_L*, p_R*, psi_R*)``."""
        planner = self._ensure_planner()
        planner.set_terminal_stance(p_left, psi_left, p_right, psi_right)
        self._scripted_queue = []
        self._external_g_step = None
        self._last_fk_step_delta = None
        self._has_finite_goal = True
        self._has_path = False
        self._stop_requested = False
        self._stop_capture_planned = False
        self._ds_hold_steps = 0
        self._u1_td_lock = None
        self._u1_locked_stop1 = False

    def set_path(
        self,
        path: Any,
        *,
        s_cursor: float | None = None,
        reset_state: bool = True,
        terminal_stance_width: float = G1_NOMINAL_STANCE_WIDTH,
        **kwargs: Any,
    ) -> Any:
        """Set a decoupled SE(2) reference path for closed-loop hybrid/A* path-following planning."""
        planner = self._ensure_path_planner()
        # Hybrid's v1.1 entry point still takes a numeric cursor.
        from supermimic.planner.hybrid_planner import HybridFootstepPlanner

        if s_cursor is None and isinstance(planner, HybridFootstepPlanner):
            s_cursor = 0.0 if reset_state else planner.path_s_cursor
        res = planner.set_path(
            path,
            s_cursor=s_cursor,
            reset_state=reset_state,
            terminal_stance_width=terminal_stance_width,
            **kwargs,
        )
        self._scripted_queue = []
        self._external_g_step = None
        self._last_fk_step_delta = None
        self._has_finite_goal = bool(kwargs.get("is_terminal", True))
        self._has_path = True
        self._stop_requested = False
        self._stop_capture_planned = False
        self._ds_hold_steps = 0
        if reset_state:
            self._pending_next_mode = None
            self._ds_rem = 0.0
            self._ds_dwell_active = False
            self._late_td_wait_s = 0.0
            self._u1_hard_lock = None
            self._u1_td_lock = None
            self._u1_locked_stop1 = False
            self._t1_hard_lock = self.default_step_duration
            self.target_lock.reset()
        return res

    def clear_path(self) -> None:
        """Clear any active SE(2) path and return to standby ``MODE_DS_STOP``."""
        self._has_path = False
        self._has_finite_goal = False
        self._stop_requested = False
        self._stop_capture_planned = False
        self._ds_hold_steps = 0
        self._pending_next_mode = None
        self._ds_rem = 0.0
        self._ds_dwell_active = False
        self._late_td_wait_s = 0.0
        self._u1_hard_lock = None
        self._u1_td_lock = None
        self._u1_locked_stop1 = False
        self._t1_hard_lock = self.default_step_duration
        self.target_lock.reset()
        if self.planner is not None:
            if hasattr(self.planner, "clear_path"):
                self.planner.clear_path()
            elif hasattr(self.planner, "reset"):
                self.planner.reset()

    def get_planner_diagnostics(self) -> dict[str, Any] | None:
        """Return cumulative diagnostics dictionary from the active planner, if supported."""
        if self.planner is not None and hasattr(self.planner, "get_diagnostics"):
            return self.planner.get_diagnostics()
        return None

    def reset_planner_diagnostics(self) -> None:
        """Reset cumulative diagnostics counters on the active planner, if supported."""
        if self.planner is not None and hasattr(self.planner, "reset_diagnostics"):
            self.planner.reset_diagnostics()

    def set_obstacles(self, obstacles: list[DynamicObstacleTube]) -> None:
        """Update dynamic obstacle tubes ``O_i(t)`` for Anytime A* & 4-step DCM-DCBF QP."""
        planner = self._ensure_planner()
        planner.set_obstacles(obstacles)

    def set_local_obstacles(
        self,
        local_tubes: Sequence[DynamicObstacleTube],
        p_td: Sequence[float] | np.ndarray | None = None,
        psi_td: float | None = None,
        t_now: float | None = None,
    ) -> list[DynamicObstacleTube]:
        """Transform ``F_stance_td`` obstacle tubes into planner odom frame with forward threat ranking (§4.3.2(4))."""
        planner = self._ensure_path_planner()
        p_use = self.estimator.stance_pos_odom if p_td is None else p_td
        psi_use = float(self.estimator.stance_yaw_odom) if psi_td is None else float(psi_td)
        t_use = float(self.t_now) if t_now is None else float(t_now)
        return planner.set_local_obstacles(local_tubes, p_use, psi_use, t_use)

    def set_local_trajectory(
        self,
        waypoints: Sequence[Sequence[float]] | np.ndarray,
        *,
        t_obs: float,
        is_terminal: bool = False,
        stop_req: bool = False,
        timeout_s: float = 2.0,
        t_now: float | None = None,
    ) -> Any:
        """Align a ``F_base(t_obs)`` trajectory into local odom via ``estimator`` and load into the planner."""
        planner = self._ensure_path_planner()
        if not hasattr(planner, "set_local_trajectory"):
            raise TypeError(f"Configured planner {type(planner).__name__} does not support set_local_trajectory().")
        t_cur = self.t_now if t_now is None else float(t_now)
        res = planner.set_local_trajectory(
            waypoints,
            t_obs=t_obs,
            estimator=self.estimator,
            t_now=t_cur,
            is_terminal=is_terminal,
            stop_req=stop_req,
            timeout_s=timeout_s,
        )
        if res is None:
            return None
        self._has_path = True
        self._has_finite_goal = bool(is_terminal)
        self._scripted_queue = []
        self._external_g_step = None
        self._last_fk_step_delta = None
        self._stop_requested = False
        self._stop_capture_planned = False
        if not stop_req:
            self._ds_hold_steps = 0
        return res

    def set_local_subgoal(
        self,
        xy: Sequence[float] | np.ndarray,
        *,
        yaw: float | None = None,
        t_obs: float,
        stop_on_arrival: bool = True,
        timeout_s: float = 2.0,
        t_now: float | None = None,
    ) -> Any:
        """Align a ``F_base(t_obs)`` subgoal (<= 4.0 m) into local odom via ``estimator`` and load into planner."""
        planner = self._ensure_path_planner()
        if not hasattr(planner, "set_local_subgoal"):
            raise TypeError(f"Configured planner {type(planner).__name__} does not support set_local_subgoal().")
        t_cur = self.t_now if t_now is None else float(t_now)
        res = planner.set_local_subgoal(
            xy,
            yaw=yaw,
            t_obs=t_obs,
            estimator=self.estimator,
            t_now=t_cur,
            stop_on_arrival=stop_on_arrival,
            timeout_s=timeout_s,
        )
        if res is None:
            return None
        self._has_path = True
        self._has_finite_goal = bool(stop_on_arrival)
        self._scripted_queue = []
        self._external_g_step = None
        self._last_fk_step_delta = None
        self._stop_requested = False
        self._stop_capture_planned = False
        self._ds_hold_steps = 0
        return res

    def set_footstep_queue(
        self,
        steps: list[FootstepTarget],
        *,
        initial_mode: int | str | None = None,
    ) -> None:
        """Load a deterministic scripted ``FootstepTarget`` queue for Sim2Sim gate tests."""
        self._scripted_queue = [s.copy() for s in steps]
        self._external_g_step = None
        self._has_finite_goal = True
        self._has_path = False
        self._stop_requested = False
        self._stop_capture_planned = False
        self._ds_hold_steps = 0
        self.target_lock.reset()
        self._u1_hard_lock = None
        self._u1_td_lock = None
        self._u1_locked_stop1 = False
        if self._scripted_queue:
            first_foot = self._scripted_queue[0].foot
            if initial_mode is not None:
                self.active_mode = parse_mode(initial_mode)
            else:
                self.active_mode = MODE_L_SWING if first_foot == FOOT_LEFT else MODE_R_SWING
            self.phi = 0.0
            self.current_step_dur = float(np.clip(self._scripted_queue[0].step_duration, 0.30, 0.55))
            self.step_id += 1

    def set_external_g_step(self, g_step: np.ndarray | None, *, in_touchdown_frame: bool = True) -> None:
        """Set or clear a direct external 17-D ``g_step`` vector."""
        if g_step is None:
            self._external_g_step = None
        else:
            self._external_g_step = np.asarray(g_step, dtype=np.float64).reshape(FOOTSTEP_GOAL_DIM).copy()
        self._external_in_touchdown_frame = bool(in_touchdown_frame)

    def request_stop_ramp(self, duration_s: float = 0.8) -> None:
        """Request graceful capture-stop transition into ``DS-stop`` (``[R1+Y]`` parity)."""
        _ = duration_s
        self._stop_requested = True
        self._stop_capture_planned = False

    def request_stop(self) -> None:
        self.request_stop_ramp()

    # ------------------------------------------------------------------ Core 50 Hz Step

    def _apply_hard_freeze_and_slip(
        self,
        g_cand: np.ndarray,
        mode: int,
        phi: float,
        dpsi_slip: float,
        *,
        apply_full_slip: bool,
        p_swing_local: np.ndarray | None,
        step_id: int | None = None,
    ) -> np.ndarray:
        """Enforce ``phi <= 0.65`` shrinking box, real-time dorsal-IMU slip counter-rotation, and ``phi > 0.70`` hard freeze."""
        out = np.asarray(g_cand, dtype=np.float64).reshape(FOOTSTEP_GOAL_DIM).copy()
        if mode == MODE_DS_STOP:
            self.target_lock.reset()
            self._u1_hard_lock = None
            self._ext_nominal_u1 = None
            return out

        phi_c = float(np.clip(phi, 0.0, 1.0))
        if self.enable_mid_swing_lock and apply_full_slip:
            # External / touchdown-frame local g_step: clamp wrt live swing FK ONLY when u_1 actually re-targeted!
            is_retargeted = (
                self._ext_nominal_u1 is not None
                and float(np.max(np.abs(out[3:8] - self._ext_nominal_u1))) > 1e-5
            )
            sw_ref = p_swing_local if is_retargeted else None
            out = self.target_lock.filter_g_step(out, p_swing_local=sw_ref, step_id=step_id)
            if phi_c <= self.phi_retarget_max or self._ext_nominal_u1 is None:
                self._ext_nominal_u1 = out[3:8].copy()

        if phi_c <= self.phi_freeze_hard:
            if self.enable_slip_compensation and apply_full_slip and abs(dpsi_slip) > 0.0:
                out = compensate_u1_slip(out, dpsi_slip)
                out = clamp_g_step_u1_bounds_np(out, mode)
            self._u1_hard_lock = out[3:8].copy()
        else:
            if self.enable_mid_swing_lock:
                if self._u1_hard_lock is None:
                    if self.enable_slip_compensation and apply_full_slip and abs(dpsi_slip) > 0.0:
                        out = compensate_u1_slip(out, dpsi_slip)
                        out = clamp_g_step_u1_bounds_np(out, mode)
                    self._u1_hard_lock = out[3:8].copy()
                else:
                    # Hardware-level strict freeze of u_1 for phi > 0.70 (only timing [8:11] & u_2 [11:17] update).
                    out[3:8] = self._u1_hard_lock.copy()
            elif self.enable_slip_compensation and apply_full_slip and abs(dpsi_slip) > 0.0:
                out = compensate_u1_slip(out, dpsi_slip)
                out = clamp_g_step_u1_bounds_np(out, mode)

        return out

    def _reconstruct_td_sole_poses(
        self,
        est: StanceEstimate,
    ) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray, float]:
        """Reconstruct pinned touchdown stance & swing sole poses in local odometry frame."""
        psi_td = float(self.estimator.stance_yaw_odom)
        p_td = self.estimator.stance_pos_odom.copy()
        c_td, s_td = math.cos(psi_td), math.sin(psi_td)
        sw = est.swing_pos_in_stance
        sw_pos_td = np.array(
            [
                float(p_td[0]) + c_td * float(sw[0]) - s_td * float(sw[1]),
                float(p_td[1]) + s_td * float(sw[0]) + c_td * float(sw[1]),
                float(p_td[2]) + float(sw[2]),
            ],
            dtype=np.float64,
        )
        sw_yaw_td = float(wrap_to_pi_np(psi_td + est.swing_yaw_in_stance))
        if est.stance_foot == FOOT_LEFT:
            return p_td, psi_td, p_td, psi_td, sw_pos_td, sw_yaw_td
        return p_td, psi_td, sw_pos_td, sw_yaw_td, p_td, psi_td

    @staticmethod
    def _compute_local_vels_for_frame(
        est: StanceEstimate,
        plan_st_foot: int,
        psi_st_plan: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Express ``(v_com_local(2), swing_vel_local(3))`` in gravity-leveled ``(plan_st_foot, psi_st_plan)``."""
        c_sp, s_sp = math.cos(psi_st_plan), math.sin(psi_st_plan)
        vx_o, vy_o = float(est.com_vel_odom[0]), float(est.com_vel_odom[1])
        v_com_local = np.array([c_sp * vx_o + s_sp * vy_o, -s_sp * vx_o + c_sp * vy_o], dtype=np.float64)

        sv = est.swing_vel_in_stance
        if est.stance_foot == plan_st_foot:
            if abs(est.dpsi_slip) > 0.0:
                c_sl, s_sl = math.cos(est.dpsi_slip), math.sin(est.dpsi_slip)
                swing_vel_local = np.array(
                    [
                        c_sl * float(sv[0]) - s_sl * float(sv[1]),
                        s_sl * float(sv[0]) + c_sl * float(sv[1]),
                        float(sv[2]),
                    ],
                    dtype=np.float64,
                )
            else:
                swing_vel_local = sv.copy()
        else:
            dyaw = float(est.stance_yaw_odom) - psi_st_plan
            c_d, s_d = math.cos(dyaw), math.sin(dyaw)
            swing_vel_local = np.array(
                [
                    -(c_d * float(sv[0]) - s_d * float(sv[1])),
                    -(s_d * float(sv[0]) + c_d * float(sv[1])),
                    -float(sv[2]),
                ],
                dtype=np.float64,
            )
        return v_com_local, swing_vel_local

    def _align_estimator_stance_foot(
        self,
        est: StanceEstimate,
        req_st: int,
        q_arr: np.ndarray,
        dq_arr: np.ndarray,
        tau_est: np.ndarray | None,
        quat_arr: np.ndarray,
        gyro_arr: np.ndarray,
        acc_b: np.ndarray | None,
        est_t_now: float,
        q_target_prev: np.ndarray | None,
    ) -> StanceEstimate:
        """Align estimator stance foot to ``req_st`` (promoting via ``force_stance_foot`` when needed)."""
        if est.stance_foot == req_st:
            return est
        prev_pos = self.estimator.stance_pos_odom.copy()
        prev_yaw = float(self.estimator.stance_yaw_odom)
        if not bool(est.contact_state[req_st]):
            self.estimator.force_stance_foot(req_st)
            dp_loc, dpsi_loc = world_to_local_pose_np(
                self.estimator.stance_pos_odom,
                self.estimator.stance_yaw_odom,
                prev_pos,
                prev_yaw,
            )
            self._last_fk_step_delta = (dp_loc, float(dpsi_loc))
        est = self.update_estimator(
            q_arr,
            dq_arr,
            tau_est=tau_est,
            quat_wxyz=quat_arr,
            gyro_b=gyro_arr,
            acc_b=acc_b,
            dt=1e-4,
            t_now=est_t_now,
            mode=self.active_mode,
            phi=0.0,
            q_target=q_target_prev,
            allow_stance_switch=True,
        )
        if est.stance_foot != req_st:
            prev_pos2 = self.estimator.stance_pos_odom.copy()
            prev_yaw2 = float(self.estimator.stance_yaw_odom)
            self.estimator.force_stance_foot(req_st)
            dp_loc2, dpsi_loc2 = world_to_local_pose_np(
                self.estimator.stance_pos_odom,
                self.estimator.stance_yaw_odom,
                prev_pos2,
                prev_yaw2,
            )
            self._last_fk_step_delta = (dp_loc2, float(dpsi_loc2))
            est = self.update_estimator(
                q_arr,
                dq_arr,
                tau_est=tau_est,
                quat_wxyz=quat_arr,
                gyro_b=gyro_arr,
                acc_b=acc_b,
                dt=1e-4,
                t_now=est_t_now,
                mode=self.active_mode,
                phi=0.0,
                q_target=q_target_prev,
                allow_stance_switch=True,
            )
        self._estimator_updated_this_tick = False
        return est

    def _choose_initial_swing_mode(
        self,
        est: StanceEstimate,
        *,
        q_arr: np.ndarray | None = None,
        dq_arr: np.ndarray | None = None,
        quat_unit: np.ndarray | None = None,
        gyro_arr: np.ndarray | None = None,
        xi_eff: np.ndarray | None = None,
        obstacles: list[DynamicObstacleTube] | None = None,
    ) -> int:
        if self._scripted_queue:
            return MODE_L_SWING if self._scripted_queue[0].foot == FOOT_LEFT else MODE_R_SWING
        if self.planner is not None and hasattr(self.planner, "choose_initial_swing_mode"):
            _, _, l_pos_td, l_yaw_td, r_pos_td, r_yaw_td = self._reconstruct_td_sole_poses(est)
            q_use = self.stand_joint_pos if q_arr is None else q_arr
            dq_use = np.zeros(NUM_JOINTS, dtype=np.float64) if dq_arr is None else dq_arr
            q_legs, _ = self._extract_leg_state(q_use, dq_use)
            qu = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if quat_unit is None else quat_unit
            gyro_use = np.zeros(3, dtype=np.float64) if gyro_arr is None else gyro_arr
            pelvis_pos_local, pelvis_yaw_local = _pelvis_pose_in_stance_fast(q_legs, qu, FOOT_LEFT)
            v_com_local, swing_vel_local = self._compute_local_vels_for_frame(est, FOOT_LEFT, l_yaw_td)
            proj_grav_b = projected_gravity(qu)
            chosen = self.planner.choose_initial_swing_mode(
                l_pos_td,
                l_yaw_td,
                r_pos_td,
                r_yaw_td,
                xi_dcm=est.xi_dcm_odom,
                com_pos_xy=est.com_pos_odom[:2],
                com_vel_xy=est.com_vel_odom[:2],
                t_now=self.t_now,
                obstacles=obstacles,
                pelvis_pos_local=pelvis_pos_local,
                pelvis_yaw_local=pelvis_yaw_local,
                v_com_local=v_com_local,
                swing_vel_local=swing_vel_local,
                proj_grav_b=proj_grav_b,
                ang_vel_b=gyro_use,
                xi_contact_hat=self._default_xi_contact() if xi_eff is None else xi_eff,
            )
            return int(parse_mode(chosen))
        # Default: keep current estimator stance foot planted on step 1 (Left stance -> Right swing).
        return MODE_R_SWING if est.stance_foot == FOOT_LEFT else MODE_L_SWING

    def _plan_emergency_stop_goal(self, est: StanceEstimate) -> None:
        planner = self._ensure_planner()
        self._has_path = False
        if not hasattr(planner, "set_terminal_stance"):
            if hasattr(planner, "set_local_trajectory"):
                mid_xy = 0.5 * (est.left_sole_pos_odom[:2] + est.right_sole_pos_odom[:2])
                mid_yaw = math.atan2(
                    math.sin(est.left_yaw_odom) + math.sin(est.right_yaw_odom),
                    math.cos(est.left_yaw_odom) + math.cos(est.right_yaw_odom),
                )
                planner.set_local_trajectory(
                    np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
                    t_obs=float(self.t_now),
                    base_pos_odom=mid_xy,
                    base_yaw_odom=float(mid_yaw),
                    t_now=float(self.t_now),
                    is_terminal=True,
                    stop_req=True,
                    timeout_s=2.0,
                )
            elif hasattr(planner, "_stop_req"):
                planner._stop_req = True
                if hasattr(planner, "_path_dirty"):
                    planner._path_dirty = True
            return
        if self.active_mode == MODE_DS_STOP:
            planner.set_terminal_stance(
                est.left_sole_pos_odom,
                est.left_yaw_odom,
                est.right_sole_pos_odom,
                est.right_yaw_odom,
            )
            return
        from supermimic.planner.dcm_dcbf_qp import compute_capture_stop_fallback

        st_foot = FOOT_RIGHT if self.active_mode == MODE_L_SWING else FOOT_LEFT
        ps = est.right_sole_pos_odom if st_foot == FOOT_RIGHT else est.left_sole_pos_odom
        psis = est.right_yaw_odom if st_foot == FOOT_RIGHT else est.left_yaw_odom
        p_sw = est.left_sole_pos_odom if st_foot == FOOT_RIGHT else est.right_sole_pos_odom
        locked_s1 = None
        if self._u1_hard_lock is not None and self.phi > self.phi_retarget_max:
            u1_p = self._u1_hard_lock[:3]
            u1_yaw = math.atan2(float(self._u1_hard_lock[4]), float(self._u1_hard_lock[3]))
            pw_l, psiw_l = local_to_world_pose_np(u1_p, u1_yaw, ps, psis)
            locked_s1 = FootstepTarget(
                foot=1 - st_foot,
                pos=pw_l,
                yaw=float(psiw_l),
                step_duration=self.current_step_dur,
                ds_duration=0.40,
            )
        # Extrapolate touchdown DCM xi_td1 = p0 + exp(omega_0 * t_rem) * (xi_0 - p0) instead of raw xi_0!
        omega_0 = float(self.estimator.omega_0)
        t1_dur = float(np.clip(self.current_step_dur, 0.30, 0.55))
        t_rem = max(0.0, (1.0 - float(np.clip(self.phi, 0.0, 1.0))) * t1_dur)
        xi_0 = np.asarray(est.xi_dcm_odom, dtype=np.float64)[:2]
        xi_td1 = ps[:2] + math.exp(omega_0 * t_rem) * (xi_0 - ps[:2])
        fb_steps, _ = compute_capture_stop_fallback(
            st_foot,
            ps,
            psis,
            xi_td1,
            obstacles=getattr(planner, "_obstacles", None),
            t_now=self.t_now,
            phi=self.phi,
            locked_step1=locked_s1,
            v_swing_max=self.v_swing_max,
            p_swing_cur=p_sw,
            omega_0=omega_0,
        )
        s1, s2 = fb_steps[0], fb_steps[1]
        pL_stop, psiL_stop = (s1.pos, s1.yaw) if s1.foot == FOOT_LEFT else (s2.pos, s2.yaw)
        pR_stop, psiR_stop = (s1.pos, s1.yaw) if s1.foot == FOOT_RIGHT else (s2.pos, s2.yaw)
        if hasattr(planner, "clear_path"):
            planner.set_terminal_stance(pL_stop, float(psiL_stop), pR_stop, float(psiR_stop))
        else:
            planner._direct_goal_pair = (pL_stop.copy(), float(psiL_stop), pR_stop.copy(), float(psiR_stop))
            planner._obj_goal_lio = None
            planner._terminal_stance = None
            planner._last_astar_time = -1e9

    def step_goal(
        self,
        g_step: np.ndarray | None = None,
        advance: bool = True,
        *,
        q: np.ndarray | None = None,
        dq: np.ndarray | None = None,
        gyro: np.ndarray | None = None,
        quat_wxyz: np.ndarray | None = None,
        tau_est: np.ndarray | None = None,
        acc_b: np.ndarray | None = None,
        left_foot_imu: Any = None,
        right_foot_imu: Any = None,
        q_target_prev: np.ndarray | None = None,
        vis_obj_rel_stance: tuple[np.ndarray, float] | None = None,
        vis_obj_world: tuple[np.ndarray, float] | None = None,
        vis_valid: bool | None = None,
        fk_step_delta: tuple[np.ndarray, float] | None = None,
        obstacles: list[DynamicObstacleTube] | None = None,
        local_obstacles: Sequence[DynamicObstacleTube] | None = None,
        ego_perception_cb: Callable[[StanceEstimate, np.ndarray, float, float], Sequence[DynamicObstacleTube] | None]
        | None = None,
        t_now: float | None = None,
        xi_contact_hat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance estimator + footstep planner/queue and return canonical ``g_step (17,)`` fp32."""
        dt = float(self.cfg.control_dt)
        est_t_now = time.monotonic() if t_now is None else float(t_now)
        ext_g = g_step if g_step is not None else self._external_g_step
        q_arr = self.stand_joint_pos if q is None else np.asarray(q, dtype=np.float64)
        dq_arr = np.zeros(NUM_JOINTS, dtype=np.float64) if dq is None else np.asarray(dq, dtype=np.float64)
        gyro_arr = np.zeros(3, dtype=np.float64) if gyro is None else np.asarray(gyro, dtype=np.float64)
        quat_arr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if quat_wxyz is None else np.asarray(quat_wxyz, dtype=np.float64)
        quat_unit = _normalize_quat_wxyz(quat_arr)
        xi_eff = self._resolve_xi_contact(xi_contact_hat)
        self.last_xi_contact_hat = xi_eff.copy()

        # ------------------------------------------------------------------ 1. Direct External 17-D g_step Mode
        if ext_g is not None and not self._stop_requested:
            raw = np.asarray(ext_g, dtype=np.float64).reshape(-1)
            if raw.size != FOOTSTEP_GOAL_DIM or not np.all(np.isfinite(raw)):
                out_ds = self._canonical_ds_stop_g_step()
                self._estimator_updated_this_tick = False
                return self._finalize_g_step(out_ds)

            dec = decode_g_step_np(raw)
            ext_mode = int(dec["mode"])
            ext_phi = float(dec["phi"])
            is_step_switch = (
                self._ext_prev_mode is None
                or ext_mode != self._ext_prev_mode
                or ext_phi < self._ext_prev_phi - 0.25
            )
            if is_step_switch:
                self.step_id += 1
                self._u1_hard_lock = None
                self._ext_nominal_u1 = None

            if not self._estimator_updated_this_tick:
                est = self.update_estimator(
                    q_arr,
                    dq_arr,
                    tau_est=tau_est,
                    quat_wxyz=quat_arr,
                    gyro_b=gyro_arr,
                    acc_b=acc_b,
                    dt=dt,
                    t_now=est_t_now,
                    mode=ext_mode,
                    phi=ext_phi,
                    q_target=q_target_prev,
                    left_foot_imu=left_foot_imu,
                    right_foot_imu=right_foot_imu,
                    allow_stance_switch=bool(is_step_switch or ext_phi <= 0.10 or ext_mode == MODE_DS_STOP),
                )
            else:
                est = self.estimator.last_estimate  # type: ignore[assignment]
            self._estimator_updated_this_tick = False

            if not advance:
                rel_r_in_l, rel_yaw = self._rel_right_in_left(est)
                out_hold = self._canonical_ds_stop_g_step(rel_r_in_l, rel_yaw)
                return self._finalize_g_step(out_hold)

            self._ext_prev_mode = ext_mode
            self._ext_prev_phi = ext_phi
            self.active_mode = ext_mode
            self.phi = ext_phi
            if float(dec["T_1"]) > 1e-3:
                self.current_step_dur = float(np.clip(float(dec["T_1"]), 0.30, 0.55))

            g_out = self._apply_hard_freeze_and_slip(
                raw,
                ext_mode,
                ext_phi,
                est.dpsi_slip,
                apply_full_slip=self._external_in_touchdown_frame,
                p_swing_local=est.swing_pos_in_stance,
                step_id=self.step_id,
            )
            if ext_mode == MODE_DS_STOP:
                self._ds_hold_steps += 1
            else:
                self._ds_hold_steps = 0
            self.t_now += dt
            return self._finalize_g_step(g_out)

        # ------------------------------------------------------------------ 2. Standby / No Goal Mode
        if not advance or (
            not self._has_finite_goal
            and not self._has_active_path()
            and not self._stop_requested
            and not self._scripted_queue
        ):
            if not self._estimator_updated_this_tick:
                est = self.update_estimator(
                    q_arr,
                    dq_arr,
                    tau_est=tau_est,
                    quat_wxyz=quat_arr,
                    gyro_b=gyro_arr,
                    acc_b=acc_b,
                    dt=dt,
                    t_now=est_t_now,
                    mode=MODE_DS_STOP,
                    phi=1.0,
                    q_target=q_target_prev,
                    left_foot_imu=left_foot_imu,
                    right_foot_imu=right_foot_imu,
                    allow_stance_switch=False,
                )
            else:
                est = self.estimator.last_estimate  # type: ignore[assignment]
            self._estimator_updated_this_tick = False
            self.active_mode = MODE_DS_STOP
            self.phi = 1.0
            if advance and self._stop_requested:
                self._ds_hold_steps += 1
            rel_r_in_l, rel_yaw = self._rel_right_in_left(est)
            out_ds = self._canonical_ds_stop_g_step(rel_r_in_l, rel_yaw)
            return self._finalize_g_step(out_ds)

        # ------------------------------------------------------------------ 3. Phase Transition & Stance Handoff
        pre_st_foot = int(self.estimator.stance_foot)
        pre_p_td = self.estimator.stance_pos_odom.copy()
        pre_psi_td = float(self.estimator.stance_yaw_odom)
        pre_dpsi_slip = float(self.estimator.dpsi_slip)
        allow_switch = False
        est_query_mode = self.active_mode
        est_query_phi = self.phi

        if self._pending_next_mode is not None:
            # Never switch stance foot prematurely on tick 1 of _ds_rem (eliminates 0.38 s frame desync!).
            if self._ds_rem <= 1e-6 and self._pending_next_mode != MODE_DS_STOP:
                est_query_mode = self._pending_next_mode
                est_query_phi = 0.0
                allow_switch = True
            elif self._ds_rem > 1e-6 and self._ds_dwell_active:
                est_query_mode = MODE_DS_STOP
                est_query_phi = 1.0
                allow_switch = False
            else:
                # Waiting for load-bearing touchdown confirmation: keep late-swing prior (< 1.0)
                est_query_mode = self.active_mode
                est_query_phi = min(float(self.phi), 0.98)
                allow_switch = False

        if not self._estimator_updated_this_tick:
            est = self.update_estimator(
                q_arr,
                dq_arr,
                tau_est=tau_est,
                quat_wxyz=quat_arr,
                gyro_b=gyro_arr,
                acc_b=acc_b,
                dt=dt,
                t_now=est_t_now,
                mode=est_query_mode,
                phi=est_query_phi,
                q_target=q_target_prev,
                left_foot_imu=left_foot_imu,
                right_foot_imu=right_foot_imu,
                allow_stance_switch=allow_switch,
            )
        else:
            est = self.estimator.last_estimate  # type: ignore[assignment]
        self._estimator_updated_this_tick = False

        if self._pending_next_mode is not None:
            landed_foot = FOOT_LEFT if self.active_mode == MODE_L_SWING else FOOT_RIGHT
            contact_confirmed = (
                (not self.require_contact_for_switch)
                or tau_est is None
                or bool(est.contact_state[landed_foot])
                or (self._late_td_wait_s >= self.max_late_touchdown_s)
            )
            if not contact_confirmed:
                # Hold in late-swing (phi <= 0.98, NOT OOD phi = 1.0!) until touchdown confirms contact.
                self._ds_dwell_active = False
                self._late_td_wait_s += dt
                self.phi = 0.98
            elif self._ds_rem > 1e-6:
                # Active double-support dwell (e.g. dynamic-obstacle yielding T_DS >= 0.15 s):
                # emit canonical MODE_DS_STOP (never OOD swing e_mode + phi=1.0), keep stance foot anchored
                # until dwell completes, and keep _ds_hold_steps = 0 so stop_done does not trigger mid-walk!
                if ego_perception_cb is not None and getattr(self.planner, "teacher", None) is not None:
                    ego_perception_cb(
                        est, self.estimator.stance_pos_odom.copy(),
                        float(self.estimator.stance_yaw_odom), self.t_now,
                    )
                self._ds_rem = max(0.0, self._ds_rem - dt)
                self._ds_dwell_active = True
                self.phi = 1.0
                self._ds_hold_steps = 0
                rel_r_in_l, rel_yaw = self._rel_right_in_left(est)
                g_dwell = self._canonical_ds_stop_g_step(rel_r_in_l, rel_yaw)
                self.t_now += dt
                return self._finalize_g_step(g_dwell)
            else:
                # Complete transition to next step (or terminal DS-stop)
                self._ds_dwell_active = False
                if self._scripted_queue:
                    self._scripted_queue.pop(0)
                if self._pending_next_mode == MODE_DS_STOP:
                    self.active_mode = MODE_DS_STOP
                    self.phi = 1.0
                else:
                    self.active_mode = self._pending_next_mode
                    self.phi = 0.0
                    self.step_id += 1
                    self._u1_hard_lock = None
                    self._u1_td_lock = None
                    self._u1_locked_stop1 = False
                    self._t1_hard_lock = self.default_step_duration
                    # Ensure estimator switches cleanly onto the supporting foot (incl. late-touchdown timeout)
                    req_st = FOOT_RIGHT if self.active_mode == MODE_L_SWING else FOOT_LEFT
                    if est.stance_foot != req_st:
                        est = self._align_estimator_stance_foot(
                            est,
                            req_st,
                            q_arr,
                            dq_arr,
                            tau_est,
                            quat_arr,
                            gyro_arr,
                            acc_b,
                            est_t_now,
                            q_target_prev,
                        )
                    self._slip_at_planner_lock = est.dpsi_slip
                self._pending_next_mode = None
                self._late_td_wait_s = 0.0

        # Refresh optional ego-perception / local F_stance_td obstacle clusters before initial DS-stop exit & planning
        local_obs_active: Sequence[DynamicObstacleTube] | None = local_obstacles
        perception_st_foot = int(est.stance_foot)
        if ego_perception_cb is not None:
            cb_tubes = ego_perception_cb(
                est,
                self.estimator.stance_pos_odom.copy(),
                float(self.estimator.stance_yaw_odom),
                self.t_now,
            )
            if cb_tubes is not None:
                local_obs_active = cb_tubes
        if local_obs_active is not None:
            self.set_local_obstacles(
                local_obs_active,
                self.estimator.stance_pos_odom,
                float(self.estimator.stance_yaw_odom),
                self.t_now,
            )
            obstacles = None

        # Start walking from initial DS-stop if goal/queue/path is active and not yet finished
        if self.active_mode == MODE_DS_STOP and not self.stop_done:
            if self._scripted_queue:
                self.active_mode = MODE_L_SWING if self._scripted_queue[0].foot == FOOT_LEFT else MODE_R_SWING
                self.phi = 0.0
                self.step_id += 1
                self._u1_hard_lock = None
                self._u1_td_lock = None
                self._u1_locked_stop1 = False
                self._t1_hard_lock = self.default_step_duration
            elif self.planner is not None and not self._stop_requested:
                if obstacles is not None:
                    self.planner.set_obstacles(obstacles)
                init_mode = self._choose_initial_swing_mode(
                    est,
                    q_arr=q_arr,
                    dq_arr=dq_arr,
                    quat_unit=quat_unit,
                    gyro_arr=gyro_arr,
                    xi_eff=xi_eff,
                    obstacles=obstacles,
                )
                if init_mode != MODE_DS_STOP:
                    self.active_mode = init_mode
                    self.phi = 0.0
                    self.step_id += 1
                    self._u1_hard_lock = None
                    self._u1_td_lock = None
                    self._u1_locked_stop1 = False
                    self._t1_hard_lock = self.default_step_duration
                    req_st = FOOT_RIGHT if self.active_mode == MODE_L_SWING else FOOT_LEFT
                    if est.stance_foot != req_st:
                        est = self._align_estimator_stance_foot(
                            est,
                            req_st,
                            q_arr,
                            dq_arr,
                            tau_est,
                            quat_arr,
                            gyro_arr,
                            acc_b,
                            est_t_now,
                            q_target_prev,
                        )
                    self._slip_at_planner_lock = est.dpsi_slip
                    if ego_perception_cb is not None and int(est.stance_foot) != perception_st_foot:
                        cb_tubes2 = ego_perception_cb(
                            est,
                            self.estimator.stance_pos_odom.copy(),
                            float(self.estimator.stance_yaw_odom),
                            self.t_now,
                        )
                        if cb_tubes2 is not None:
                            self.set_local_obstacles(
                                cb_tubes2,
                                self.estimator.stance_pos_odom,
                                float(self.estimator.stance_yaw_odom),
                                self.t_now,
                            )

        if self._stop_requested and not self._stop_capture_planned:
            self._scripted_queue = []
            self._plan_emergency_stop_goal(est)
            self._stop_capture_planned = True

        # Reconstruct pinned touchdown stance frame (excluding intra-step yaw slip dpsi_slip) for
        # planner/queue so discrete A* primitives (dpsi=0) do not drift with a slipping stance sole;
        # then apply real-time dorsal-IMU counter-rotation u_1 <- R_z(-dpsi_slip) u_1 and IMMEDIATELY
        # re-apply anti-crossing & training-aligned bound clamping so +0.15 rad slip cannot rotate
        # dy=0.15 m into crossed legs (< 0.15 m)!
        p_td, psi_td, l_pos_td, l_yaw_td, r_pos_td, r_yaw_td = self._reconstruct_td_sole_poses(est)

        l_pos_plan, l_yaw_plan = l_pos_td, l_yaw_td
        r_pos_plan, r_yaw_plan = r_pos_td, r_yaw_td
        vis_rel_for_plan = vis_obj_rel_stance
        if vis_obj_rel_stance is not None:
            vp, vpsi = vis_obj_rel_stance
            vp_arr = np.asarray(vp, dtype=np.float64)
            vp3 = np.array([vp_arr[0], vp_arr[1], 0.0], dtype=np.float64) if vp_arr.size == 2 else vp_arr[:3]
            if est.stance_foot != pre_st_foot:
                # Re-express vis_obj_rel_stance from the pre-step live stance frame into the new touchdown frame.
                vo_w, vo_psi = local_to_world_pose_np(vp3, float(vpsi), pre_p_td, pre_psi_td + pre_dpsi_slip)
                vis_rel_for_plan = world_to_local_pose_np(vo_w, float(vo_psi), p_td, psi_td)
            elif abs(est.dpsi_slip) > 0.0:
                vp_rot, vpsi_rot = local_to_world_pose_np(vp3, float(vpsi), np.zeros(3), est.dpsi_slip)
                vis_rel_for_plan = (vp_rot, float(vpsi_rot))

        # ------------------------------------------------------------------ 4. Scripted Queue Mode
        if self._scripted_queue:
            s1 = self._scripted_queue[0]
            self.current_step_dur = float(np.clip(s1.step_duration, 0.30, 0.55))
            self.current_ds_dur = float(max(0.0, s1.ds_duration))
            st_foot = FOOT_RIGHT if self.active_mode == MODE_L_SWING else FOOT_LEFT
            ps = r_pos_td if st_foot == FOOT_RIGHT else l_pos_td
            psis = r_yaw_td if st_foot == FOOT_RIGHT else l_yaw_td

            if len(self._scripted_queue) >= 2:
                s2 = self._scripted_queue[1]
                p_u2, psi_u2 = s2.pos, s2.yaw
                stop2 = 1.0 if (s1.is_stop or s2.is_stop) else 0.0
            else:
                p_u2, psi_u2 = None, None
                stop2 = 1.0

            phi_emit = min(float(self.phi), 0.98) if self._pending_next_mode is not None else float(self.phi)
            g_raw = encode_g_step_np(
                self.active_mode,
                ps,
                psis,
                s1.pos,
                s1.yaw,
                phi=phi_emit,
                T_1=self.current_step_dur,
                p_u2=p_u2,
                psi_u2=psi_u2,
                stop_flag_2=stop2,
            )
            # Apply slip counter-rotation then enforce anti-crossover & training bounds
            if self.phi <= self.phi_freeze_hard:
                g_out = g_raw
                if self.enable_slip_compensation and abs(est.dpsi_slip) > 0.0:
                    g_out = compensate_u1_slip(g_out, est.dpsi_slip)
                g_out = clamp_g_step_u1_bounds_np(g_out, self.active_mode)
                self._u1_hard_lock = g_out[3:8].copy()
            else:
                g_out = g_raw.copy()
                if self.enable_mid_swing_lock and self._u1_hard_lock is not None:
                    g_out[3:8] = self._u1_hard_lock.copy()
                else:
                    g_out = clamp_g_step_u1_bounds_np(g_out, self.active_mode)
            if self._pending_next_mode is None:
                phi_next = self.phi + dt / self.current_step_dur
                if phi_next >= 1.0 - 1e-9:
                    next_m = (
                        MODE_DS_STOP
                        if len(self._scripted_queue) == 1 or s1.is_stop
                        else (MODE_L_SWING if self._scripted_queue[1].foot == FOOT_LEFT else MODE_R_SWING)
                    )
                    self._pending_next_mode = next_m
                    # Arm DS dwell only for T_DS >= ds_dwell_min_s; defer _ds_dwell_active until touchdown confirms contact.
                    self._ds_rem = float(self.current_ds_dur) if self.current_ds_dur >= self.ds_dwell_min_s else 0.0
                    self._ds_dwell_active = False
                else:
                    self.phi = phi_next
            self._ds_hold_steps = 0
            self.t_now += dt
            return self._finalize_g_step(g_out)

        # ------------------------------------------------------------------ 5. Closed-Loop Hierarchical / Hybrid Planner Mode
        planner = self._ensure_planner()
        if obstacles is not None:
            planner.set_obstacles(obstacles)

        p_sw_plan = l_pos_plan if self.active_mode == MODE_L_SWING else r_pos_plan
        plan_st_foot = FOOT_RIGHT if self.active_mode == MODE_L_SWING else FOOT_LEFT
        fk_delta_use = fk_step_delta
        if fk_delta_use is None and self._last_fk_step_delta is not None and est.stance_foot == plan_st_foot:
            fk_delta_use = self._last_fk_step_delta
        self._last_fk_step_delta = None

        phi_plan = min(float(self.phi), 0.98) if (self._pending_next_mode is not None and self.active_mode != MODE_DS_STOP) else float(self.phi)
        plan_kwargs: dict[str, Any] = {
            "phi": phi_plan,
            "xi_dcm": est.xi_dcm_odom,
            "t_now": self.t_now,
            "p_swing_est": p_sw_plan,
            "vis_obj_rel_stance": vis_rel_for_plan,
            "vis_obj_world": vis_obj_world,
            "vis_valid": vis_valid,
            "fk_step_delta": fk_delta_use,
            "obstacles": None,
            "step_id": self.step_id,
            "ds_canonical_u2": True,
        }
        if self._planner_accepts_hybrid_state(planner):
            q_legs, dq_legs = self._extract_leg_state(q_arr, dq_arr)
            psi_st_plan = r_yaw_plan if plan_st_foot == FOOT_RIGHT else l_yaw_plan
            pelvis_pos_local, pelvis_yaw_local = _pelvis_pose_in_stance_fast(q_legs, quat_unit, plan_st_foot)
            v_com_local, swing_vel_local = self._compute_local_vels_for_frame(est, plan_st_foot, psi_st_plan)
            proj_grav_b = projected_gravity(quat_unit)
            if self._u1_td_lock is not None and self.active_mode != MODE_DS_STOP:
                active_u1_local: np.ndarray | None = self._u1_td_lock[:3]
                active_u1_yaw: float | None = math.atan2(float(self._u1_td_lock[4]), float(self._u1_td_lock[3]))
                active_stop_1: float | None = 1.0 if self._u1_locked_stop1 else 0.0
                active_t1_dur: float | None = float(self._t1_hard_lock)
            else:
                active_u1_local = None
                active_u1_yaw = None
                active_stop_1 = None
                active_t1_dur = None
            plan_kwargs.update(
                com_pos_xy=est.com_pos_odom[:2],
                com_vel_xy=est.com_vel_odom[:2],
                q_legs=q_legs,
                dq_legs=dq_legs,
                pelvis_pos_local=pelvis_pos_local,
                pelvis_yaw_local=pelvis_yaw_local,
                v_com_local=v_com_local,
                swing_vel_local=swing_vel_local,
                proj_grav_b=proj_grav_b,
                ang_vel_b=gyro_arr,
                xi_contact_hat=xi_eff,
                active_u1_local=active_u1_local,
                active_u1_yaw=active_u1_yaw,
                active_stop_1=active_stop_1,
                active_t1_dur=active_t1_dur,
            )
        if getattr(planner, "teacher", None) is not None:
            plan_kwargs["teacher_step_delta"] = np.array(
                (*est.last_step_delta_xy, est.last_step_delta_yaw), dtype=np.float32
            )
        plan: FootstepPlan = planner.plan_step(
            self.active_mode,
            l_pos_plan,
            l_yaw_plan,
            r_pos_plan,
            r_yaw_plan,
            **plan_kwargs,
        )
        self.last_plan = plan

        if plan.mode == MODE_DS_STOP:
            self.active_mode = MODE_DS_STOP
            self.phi = 1.0
            self._pending_next_mode = None
            self._ds_rem = 0.0
            self._ds_dwell_active = False
            self._u1_hard_lock = None
            self._u1_td_lock = None
            self._u1_locked_stop1 = False
            self._ds_hold_steps += 1
            self.t_now += dt
            return self._finalize_g_step(plan.g_step)

        s1 = plan.steps[0]
        if self.enable_mid_swing_lock and self.phi > self.phi_retarget_max and self._u1_td_lock is not None:
            self.current_step_dur = float(self._t1_hard_lock)
        else:
            self.current_step_dur = float(np.clip(s1.step_duration, 0.30, 0.55))
        self.current_ds_dur = float(max(0.0, s1.ds_duration))

        # Apply real-time dorsal-IMU yaw-slip counter-rotation u_1 <- R_z(-dpsi_slip) u_1 (phi <= 0.70)
        # followed immediately by anti-crossing & training-bound projection so yaw slip can never cross legs!
        # For phi > phi_retarget_max (0.65), freeze touchdown-frame (u_1, T_1, stop_1) with zero drift.
        g_out = plan.g_step.copy()
        if self.phi <= self.phi_retarget_max or not self.enable_mid_swing_lock or self._u1_td_lock is None:
            self._u1_td_lock = g_out[3:8].copy()
            self._t1_hard_lock = self.current_step_dur
            self._u1_locked_stop1 = bool(s1.is_stop)
            if self.phi <= self.phi_freeze_hard:
                if self.enable_slip_compensation and abs(est.dpsi_slip) > 0.0:
                    g_out = compensate_u1_slip(g_out, est.dpsi_slip)
                g_out = clamp_g_step_u1_bounds_np(g_out, self.active_mode)
                self._u1_hard_lock = g_out[3:8].copy()
            elif self.enable_mid_swing_lock and self._u1_hard_lock is not None:
                g_out[3:8] = self._u1_hard_lock.copy()
        elif self.phi <= self.phi_freeze_hard:
            g_out[10] = max(0.0, (1.0 - phi_plan) * self._t1_hard_lock)
            if self.enable_slip_compensation and abs(est.dpsi_slip) > 0.0:
                g_out[3:8] = self._u1_td_lock.copy()
                g_out = compensate_u1_slip(g_out, est.dpsi_slip)
                g_out = clamp_g_step_u1_bounds_np(g_out, self.active_mode)
                self._u1_hard_lock = g_out[3:8].copy()
            elif self._u1_hard_lock is not None:
                g_out[3:8] = self._u1_hard_lock.copy()
        else:
            g_out[10] = max(0.0, (1.0 - phi_plan) * self._t1_hard_lock)
            if self._u1_hard_lock is not None:
                g_out[3:8] = self._u1_hard_lock.copy()

        if self._pending_next_mode is None:
            phi_next = self.phi + dt / self.current_step_dur
            if phi_next >= 1.0 - 1e-9:
                next_swing = MODE_R_SWING if self.active_mode == MODE_L_SWING else MODE_L_SWING
                self._pending_next_mode = next_swing
                # Arm DS dwell only for T_DS >= ds_dwell_min_s; defer _ds_dwell_active until touchdown confirms contact.
                self._ds_rem = float(self.current_ds_dur) if self.current_ds_dur >= self.ds_dwell_min_s else 0.0
                self._ds_dwell_active = False
            else:
                self.phi = phi_next

        self._ds_hold_steps = 0
        self.t_now += dt
        return self._finalize_g_step(g_out)


@dataclass
class DeployConfig:
    """Robot constants dumped from the training model by supermimic.deploy.export (deploy_config.json)."""

    joint_names: list[str]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    joint_lower: np.ndarray  # hard MJCF range
    joint_upper: np.ndarray
    velocity_limit: np.ndarray
    soft_limit_factor: float = 0.9
    control_dt: float = 0.02
    obs_history: int = HISTORY
    goal_dim: int = FUTURE * GOAL_FEAT_DIM
    footstep_walk: bool = False
    elbow_soft_upper: float | None = None

    def __post_init__(self) -> None:
        if self.footstep_walk:
            if self.obs_history == HISTORY:
                self.obs_history = OMNI_HISTORY
            if self.goal_dim == FUTURE * GOAL_FEAT_DIM:
                self.goal_dim = FOOTSTEP_GOAL_DIM

    @classmethod
    def load(cls, path: str | Path) -> DeployConfig:
        d = json.loads(Path(path).read_text())
        arr = lambda k: np.asarray(d[k], dtype=np.float64)
        footstep = bool(d.get("footstep_walk", False))
        if footstep:
            default_hist = OMNI_HISTORY
            default_goal = FOOTSTEP_GOAL_DIM
        else:
            default_hist = HISTORY
            default_goal = FUTURE * GOAL_FEAT_DIM
        elbow_raw = d.get("elbow_soft_upper", None)
        return cls(
            joint_names=list(d["joint_names"]),
            default_joint_pos=arr("default_joint_pos"),
            action_scale=arr("action_scale"),
            kp=arr("kp"),
            kd=arr("kd"),
            effort_limit=arr("effort_limit"),
            joint_lower=arr("joint_lower"),
            joint_upper=arr("joint_upper"),
            velocity_limit=arr("velocity_limit"),
            soft_limit_factor=float(d.get("soft_limit_factor", 0.9)),
            control_dt=float(d.get("control_dt", 0.02)),
            obs_history=int(d.get("obs_history", default_hist)),
            goal_dim=int(d.get("goal_dim", default_goal)),
            footstep_walk=footstep,
            elbow_soft_upper=None if elbow_raw is None else float(elbow_raw),
        )

    @property
    def soft_lower(self) -> np.ndarray:
        mid, half = 0.5 * (self.joint_lower + self.joint_upper), 0.5 * (self.joint_upper - self.joint_lower)
        return mid - self.soft_limit_factor * half

    @property
    def soft_upper(self) -> np.ndarray:
        mid, half = 0.5 * (self.joint_lower + self.joint_upper), 0.5 * (self.joint_upper - self.joint_lower)
        up = mid + self.soft_limit_factor * half
        if self.elbow_soft_upper is not None:
            cap = float(self.elbow_soft_upper)
            for jname in ("left_elbow_joint", "right_elbow_joint"):
                if jname in self.joint_names:
                    idx = self.joint_names.index(jname)
                    up[idx] = min(up[idx], cap)
        return up


@dataclass
class Clip:
    """Precomputed per-clip reference (supermimic.deploy.export goal tables)."""

    name: str
    goal: np.ndarray  # (T, 68) goal features, fp32
    joint_pos: np.ndarray  # (T, 29) reference joint positions (start / end poses)
    proj_grav: np.ndarray  # (T, 3) reference pelvis projected gravity (abort check)

    @classmethod
    def load(cls, path: str | Path) -> Clip:
        z = np.load(path)
        return cls(name=str(z["name"]), goal=z["goal"].astype(np.float32), joint_pos=z["joint_pos"].astype(np.float64), proj_grav=z["proj_grav"].astype(np.float64))

    @property
    def num_frames(self) -> int:
        return self.goal.shape[0]


@dataclass
class SafetyCfg:
    clamp_soft_limits: bool = False
    clamp_torque: bool = True
    torque_clamp_factor: float = 1.5
    max_tilt_err: float = 0.35  # rad between robot and reference pelvis gravity directions
    max_vel_frac: float = 0.8  # of the joint velocity limit
    max_abs_action: float = 50.0  # raw network output; |a| this large means something is badly wrong
    # Footstep-mode spin-out guard: world-vertical yaw divergence |wz_w - expected_wz| > max_yaw_err for >= max_yaw_err_s.
    max_yaw_err: float = 3.0  # rad/s
    max_yaw_err_s: float = 0.20  # s


@dataclass
class StepResult:
    q_target: np.ndarray  # (29,) clamped joint targets to send
    action: np.ndarray  # (29,) raw network output (fed back as last action)
    frame: int  # reference frame the robot should be at after this step
    done: bool  # clip finished or footstep DS-stop converged
    abort: str | None  # reason to drop to damping, or None
    n_clamped: int  # how many joints were clamped this step
    g_step: np.ndarray | None = None  # (17,) active discrete footstep goal in footstep_walk mode, else None


class OnnxPolicy:
    def __init__(self, path: str | Path, threads: int = 1):
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            self.backend = "onnxruntime"
            self.output_names: list[str] = [o.name for o in self.sess.get_outputs()]
        except ImportError:
            import onnx as onnx_lib
            from onnx.reference import ReferenceEvaluator

            self.sess = ReferenceEvaluator(onnx_lib.load(str(path)))
            self.backend = "onnx.reference"
            self.output_names = list(getattr(self.sess, "output_names", ["action"]))
        self.last_xi_contact: np.ndarray | None = None
        self._xi_output_name: str | None = next(
            (n for n in ("xi_contact", "xi_contact_hat", "aux_contact") if n in self.output_names),
            None,
        )

    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        feeds = {"obs": obs[None].astype(np.float32), "goal": goal[None].astype(np.float32)}
        if self._xi_output_name is None:
            out = self.sess.run(["action"], feeds)
            return out[0][0].astype(np.float64)
        out = self.sess.run(["action", self._xi_output_name], feeds)
        self.last_xi_contact = _coerce_xi_contact_6(out[1][0])
        return out[0][0].astype(np.float64)


@dataclass
class DeployCore:
    cfg: DeployConfig
    policy: object  # callable (obs[930|1395], goal[680|17]) -> action[29]
    clip: Clip | FootstepGoalSource
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    history_len: int | None = None

    def __post_init__(self):
        if self.history_len is None:
            self.history_len = int(self.cfg.obs_history)
        self.reset()

    @property
    def is_footstep_mode(self) -> bool:
        return isinstance(self.clip, FootstepGoalSource)

    # ------------------------------------------------------------------ state

    def reset(self, start_frame: int = 0) -> None:
        """Call right before the first policy step; the robot is assumed to be at `start_frame`."""
        self.frame = int(start_frame)
        self.last_action = np.zeros(NUM_JOINTS)
        self._last_q_target: np.ndarray | None = None
        self._last_xi_contact: np.ndarray | None = None
        self.hist: np.ndarray | None = None  # (history_len, 93), oldest first
        self._yaw_div_steps = 0
        if isinstance(self.clip, FootstepGoalSource):
            self.clip.reset()

    def obs_frame(self, q: np.ndarray, dq: np.ndarray, gyro: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
        return np.concatenate([q - self.cfg.default_joint_pos, dq, gyro, projected_gravity(quat_wxyz), self.last_action])

    def observation(self, q, dq, gyro, quat_wxyz) -> np.ndarray:
        """Push one frame into the history and return the flattened term-major (history_len * 93,) observation."""
        hlen = int(self.history_len or self.cfg.obs_history)
        f = self.obs_frame(np.asarray(q, float), np.asarray(dq, float), np.asarray(gyro, float), np.asarray(quat_wxyz, float))
        if self.hist is None:
            self.hist = np.repeat(f[None], hlen, axis=0)
        else:
            self.hist = np.concatenate([self.hist[1:], f[None]], axis=0)
        parts, o = [], 0
        for _, d in OBS_TERMS:
            parts.append(self.hist[:, o : o + d].reshape(-1))  # term-major: all hlen frames of one term
            o += d
        return np.concatenate(parts)

    def goal(self, g_step: np.ndarray | None = None, advance: bool = True) -> np.ndarray:
        if isinstance(self.clip, FootstepGoalSource):
            return self.clip.step_goal(g_step=g_step, advance=advance)
        last = self.clip.num_frames - 1
        idx = np.minimum(self.frame + 1 + np.arange(FUTURE), last)
        return self.clip.goal[idx].reshape(-1)

    # ------------------------------------------------------------------ step

    def switch_clip(self, clip: Clip | FootstepGoalSource, frame: int = 0) -> None:
        """Continue with another reference without resetting the observation history or the last action."""
        self.clip = clip
        self.frame = int(np.clip(frame, 0, max(clip.num_frames - 1, 0)))
        self._yaw_div_steps = 0

    def close(self) -> None:
        """Stop any background worker owned by the active goal source (e.g. async A*)."""
        if hasattr(self.clip, "close"):
            self.clip.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def step(
        self,
        q,
        dq,
        gyro,
        quat_wxyz,
        advance: bool = True,
        *,
        g_step: np.ndarray | None = None,
        tau_est: np.ndarray | None = None,
        acc_b: np.ndarray | None = None,
        left_foot_imu: Any = None,
        right_foot_imu: Any = None,
        vis_obj_rel_stance: tuple[np.ndarray, float] | None = None,
        vis_obj_world: tuple[np.ndarray, float] | None = None,
        vis_valid: bool | None = None,
        obstacles: list[DynamicObstacleTube] | None = None,
        local_obstacles: Sequence[DynamicObstacleTube] | None = None,
        ego_perception_cb: Callable[[StanceEstimate, np.ndarray, float, float], Sequence[DynamicObstacleTube] | None]
        | None = None,
        t_now: float | None = None,
        xi_contact_hat: np.ndarray | None = None,
    ) -> StepResult:
        """advance=False keeps the reference fixed (standby on a static/DS-stop reference); done stays False."""
        q, dq, gyro = np.asarray(q, float), np.asarray(dq, float), np.asarray(gyro, float)
        quat_wxyz = np.asarray(quat_wxyz, float)
        if isinstance(self.clip, FootstepGoalSource):
            xi_use = xi_contact_hat
            if xi_use is None:
                xi_pol = _extract_policy_xi_contact(self.policy)
                xi_use = xi_pol if xi_pol is not None else self._last_xi_contact
            g_vec = self.clip.step_goal(
                g_step=g_step,
                advance=advance,
                q=q,
                dq=dq,
                gyro=gyro,
                quat_wxyz=quat_wxyz,
                tau_est=tau_est,
                acc_b=acc_b,
                left_foot_imu=left_foot_imu,
                right_foot_imu=right_foot_imu,
                q_target_prev=self._last_q_target,
                vis_obj_rel_stance=vis_obj_rel_stance,
                vis_obj_world=vis_obj_world,
                vis_valid=vis_valid,
                obstacles=obstacles,
                local_obstacles=local_obstacles,
                ego_perception_cb=ego_perception_cb,
                t_now=t_now,
                xi_contact_hat=xi_use,
            )
            active_g_step = self.clip.last_g_step.copy()
            expected_wz = self.clip.nominal_yaw_rate if advance else None
        else:
            g_vec = self.goal(advance=advance)
            active_g_step = None
            expected_wz = None

        abort = self._check(q, dq, gyro, quat_wxyz, expected_wz=expected_wz)
        n = np.linalg.norm(quat_wxyz)
        obs = self.observation(q, dq, gyro, quat_wxyz / n if np.isfinite(n) and n > 0.5 else np.array([1.0, 0.0, 0.0, 0.0]))
        a = np.asarray(self.policy(obs, g_vec), float)
        xi_after = _extract_policy_xi_contact(self.policy)
        if xi_after is not None:
            self._last_xi_contact = xi_after
        if not np.all(np.isfinite(a)):
            abort = abort or "non-finite action"
            a = np.zeros(NUM_JOINTS)
        elif np.max(np.abs(a)) > self.safety.max_abs_action:
            abort = abort or f"action magnitude {np.max(np.abs(a)):.1f}"
        q_t, n_clamped = self.targets(a, q, dq)
        self.last_action = a
        self._last_q_target = q_t.copy()
        if advance:
            self.frame += 1
        if isinstance(self.clip, FootstepGoalSource):
            done = bool(advance and self.clip.stopping and self.clip.stop_done)
        else:
            done = bool(advance and self.frame >= self.clip.num_frames - 1)
        return StepResult(
            q_target=q_t,
            action=a,
            frame=self.frame,
            done=done,
            abort=abort,
            n_clamped=n_clamped,
            g_step=active_g_step,
        )

    def targets(self, a: np.ndarray, q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, int]:
        c = self.cfg
        raw = a * c.action_scale + c.default_joint_pos
        q_t = raw.copy()
        if self.safety.clamp_torque:
            tau = self.safety.torque_clamp_factor * c.effort_limit
            lo = q + (-tau + c.kd * dq) / c.kp
            hi = q + (tau + c.kd * dq) / c.kp
            q_t = np.clip(q_t, lo, hi)
        if self.safety.clamp_soft_limits:
            q_t = np.clip(q_t, c.soft_lower, c.soft_upper)
        return q_t, int(np.count_nonzero(np.abs(q_t - raw) > 1e-9))

    def _check(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        quat_wxyz: np.ndarray,
        expected_wz: float | None = None,
    ) -> str | None:
        s = self.safety
        if not (np.all(np.isfinite(quat_wxyz)) and np.all(np.isfinite(gyro))):
            return "non-finite IMU"
        if abs(np.linalg.norm(quat_wxyz) - 1.0) > 0.05:
            return f"bad IMU quaternion norm {np.linalg.norm(quat_wxyz):.3f}"
        g_robot = projected_gravity(quat_wxyz / np.linalg.norm(quat_wxyz))
        pg = self.clip.proj_grav
        g_ref = pg[min(self.frame, len(pg) - 1)]
        cosang = float(np.clip(np.dot(g_robot, g_ref) / (np.linalg.norm(g_robot) * np.linalg.norm(g_ref) + 1e-9), -1.0, 1.0))
        tilt = float(np.arccos(cosang))
        if tilt > s.max_tilt_err:
            return f"tilt error {np.degrees(tilt):.0f} deg"
        over = np.abs(dq) > s.max_vel_frac * self.cfg.velocity_limit
        if np.any(over):
            j = int(np.argmax(np.abs(dq) / self.cfg.velocity_limit))
            return f"joint velocity {self.cfg.joint_names[j]} {dq[j]:.1f} rad/s"
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(dq))):
            return "non-finite state"
        wz_ref = expected_wz
        if wz_ref is not None and np.isfinite(s.max_yaw_err) and s.max_yaw_err > 0.0:
            wz_w = world_yaw_rate(quat_wxyz, gyro)
            yaw_err = abs(wz_w - wz_ref)
            if yaw_err > s.max_yaw_err:
                self._yaw_div_steps += 1
                need = max(1, round(s.max_yaw_err_s / max(self.cfg.control_dt, 1e-6)))
                if self._yaw_div_steps >= need:
                    return f"spin-out yaw divergence |wz={wz_w:.2f} - cmd={wz_ref:.2f}| = {yaw_err:.2f} rad/s"
            else:
                self._yaw_div_steps = 0
        else:
            self._yaw_div_steps = 0
        return None


# Goal feature layout per frame (68): q-q0 [0:29] | dq [29:58] | proj grav [58:61] | ang vel body [61:64] |
# lin vel heading [64:67] | height [67].
_GOAL_RATE_COLS = np.r_[29:58, 61:67]


def static_clip(clip: Clip, frame: int) -> Clip:
    """A standing-still reference at one frame of `clip`: same pose, gravity and height, all rates zero."""
    frame = int(np.clip(frame, 0, clip.num_frames - 1))
    g = clip.goal[frame].copy()
    g[_GOAL_RATE_COLS] = 0.0
    return Clip(
        name=f"{clip.name}@{frame}_static",
        goal=np.repeat(g[None], 2, 0),
        joint_pos=np.repeat(clip.joint_pos[frame][None], 2, 0),
        proj_grav=np.repeat(clip.proj_grav[frame][None], 2, 0),
    )


def interpolate_pose(q_from: np.ndarray, q_to: np.ndarray, t: float, duration: float) -> np.ndarray:
    """Smooth (cosine) interpolation used to bring the robot to a clip's first-frame pose."""
    s = float(np.clip(t / max(duration, 1e-6), 0.0, 1.0))
    s = 0.5 - 0.5 * np.cos(np.pi * s)
    return q_from + s * (q_to - q_from)
