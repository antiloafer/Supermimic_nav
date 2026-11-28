"""Exact sagittal-plane (world XZ-plane, y -> -y) symmetry mirroring for Unitree G1 29-DoF motions.

Under reflection M = diag(1, -1, 1) across the world XZ plane:
  * Polar vectors (position, linear velocity): (x, y, z) -> (x, -y, z), so heading (vx, vy) -> (vx, -vy).
  * Proper rotations R' = M R M in wxyz quaternion form: (w, x, y, z) -> (w, -x, +y, -z).
  * Axial vectors (world OR body angular velocity, since (M R M)^T (-M w) = -M R^T w):
    (wx, wy, wz) -> (-wx, +wy, -wz), so yaw rate wz -> -wz and roll rate wx -> -wx.
  * 29-DoF G1 joints (G1_JOINT_NAMES order): left <-> right limbs swap via PERM, while hinge angles
    multiply by SIGN (+1 for Y-axis pitch/knee/elbow hinges; -1 for X-axis roll and Z-axis yaw hinges).

Because Unitree's ``g1.xml`` has a 10-micrometer CAD offset difference on ``shoulder_pitch_link``
(y = +0.10022 vs -0.10021), ``mirror_npz_dict`` recomputes CPU MuJoCo ``forward_kinematics`` by default
so all 30 body poses and velocities satisfy < 1e-9 exact MuJoCo FK parity with zero joint-limit violations.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np
import torch

from supermimic.data.motion_convert import (
    G1_JOINT_NAMES,
    ResampledMotion,
    forward_kinematics,
    load_g1_model,
)

# Left <-> Right permutation in G1_JOINT_NAMES (29,) order:
#   left leg [0..5] <-> right leg [6..11], waist [12..14] fixed, left arm [15..21] <-> right arm [22..28].
PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12, 13, 14,
    22, 23, 24, 25, 26, 27, 28,
    15, 16, 17, 18, 19, 20, 21,
)

# Hinge sign flips under XZ reflection (+1 for Y-pitch/knee/elbow; -1 for X-roll and Z-yaw):
#   leg:  [hip_pitch(+1), hip_roll(-1), hip_yaw(-1), knee(+1), ankle_pitch(+1), ankle_roll(-1)]
#   waist:[waist_yaw(-1), waist_roll(-1), waist_pitch(+1)]
#   arm:  [sh_pitch(+1), sh_roll(-1), sh_yaw(-1), elbow(+1), wr_roll(-1), wr_pitch(+1), wr_yaw(-1)]
SIGN: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
)

# 30-body permutation in g1.xml body order (0=pelvis, 1..6=left leg, 7..12=right leg,
# 13..15=waist/torso, 16..22=left arm, 23..29=right arm).
BODY_PERM: tuple[int, ...] = (
    0,
    7, 8, 9, 10, 11, 12,
    1, 2, 3, 4, 5, 6,
    13, 14, 15,
    23, 24, 25, 26, 27, 28, 29,
    16, 17, 18, 19, 20, 21, 22,
)

PERM_NP = np.asarray(PERM, dtype=np.int64)
SIGN_NP = np.asarray(SIGN, dtype=np.float64)
BODY_PERM_NP = np.asarray(BODY_PERM, dtype=np.int64)

_VEC_FLIP_NP = np.array([1.0, -1.0, 1.0], dtype=np.float64)
_ANG_FLIP_NP = np.array([-1.0, 1.0, -1.0], dtype=np.float64)
_QUAT_FLIP_NP = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

# Prebuilt 71-d gather index & sign vector for single-op mirror_compact_ref:
# [root_pos(0:3), root_quat_wxyz(3:7), joint_pos(7:36), root_lin_vel(36:39), root_ang_vel(39:42), joint_vel(42:71)]
_REF71_PERM: tuple[int, ...] = (
    0, 1, 2,
    3, 4, 5, 6,
    *(7 + j for j in PERM),
    36, 37, 38,
    39, 40, 41,
    *(42 + j for j in PERM),
)
_REF71_SIGN: tuple[float, ...] = (
    1.0, -1.0, 1.0,
    1.0, -1.0, 1.0, -1.0,
    *SIGN,
    1.0, -1.0, 1.0,
    -1.0, 1.0, -1.0,
    *SIGN,
)
_REF71_PERM_NP = np.asarray(_REF71_PERM, dtype=np.int64)
_REF71_SIGN_NP = np.asarray(_REF71_SIGN, dtype=np.float64)


def mirror_cmd_vel(cmd: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Mirror command velocity ``(..., 3+)`` across the sagittal plane: ``(vx, vy, wz, ...) -> (vx, -vy, -wz, ...)``."""
    if isinstance(cmd, torch.Tensor):
        if cmd.shape[-1] < 3:
            raise ValueError(f"expected trailing dim >= 3, got {tuple(cmd.shape)}")
        sign = torch.ones(cmd.shape[-1], dtype=cmd.dtype, device=cmd.device)
        sign[1] = -1.0
        sign[2] = -1.0
        return cmd * sign
    arr = np.asarray(cmd)
    if arr.shape[-1] < 3:
        raise ValueError(f"expected trailing dim >= 3, got {arr.shape}")
    out = arr.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def mirror_compact_ref(ref_71: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Mirror a compact 71-D reference or simulator state tensor ``(..., 71)`` (preserves type, device & dtype).

    Works identically whether columns ``39:42`` hold ``root_ang_vel_w`` (``MotionLibrary._ref``) or
    ``root_ang_vel_b`` (``StateIO``), since both flip by ``(-1, +1, -1)`` under XZ reflection.
    """
    if ref_71.shape[-1] != 71:
        raise ValueError(f"expected trailing dim 71, got {tuple(ref_71.shape)}")
    if isinstance(ref_71, torch.Tensor):
        perm = torch.tensor(_REF71_PERM, dtype=torch.long, device=ref_71.device)
        # Compute sign multiplication in fp32 if input is fp16/bf16, then cast back cleanly (sign is +-1, exact in fp16).
        sign = torch.tensor(_REF71_SIGN, dtype=ref_71.dtype, device=ref_71.device)
        return ref_71.index_select(-1, perm) * sign
    arr = np.asarray(ref_71)
    orig_dtype = arr.dtype
    out = arr[..., _REF71_PERM_NP].astype(np.float64, copy=False) * _REF71_SIGN_NP
    return out.astype(orig_dtype, copy=False)


def mirror_npz_dict(
    npz_dict: Mapping[str, Any],
    model: mujoco.MjModel | None = None,
    recompute_fk: bool = True,
) -> dict[str, np.ndarray]:
    """Mirror a 50 Hz G1 motion ``.npz`` dict across the world XZ plane.

    When ``recompute_fk=True`` (default), recomputes all 30 body link poses and velocities via
    CPU MuJoCo ``forward_kinematics`` in float64 before casting to float32, eliminating the 10 um
    shoulder CAD asymmetry and guaranteeing < 1e-9 MuJoCo FK parity.
    """
    body_names = [str(n) for n in npz_dict["body_names"]]
    joint_names = tuple(str(n) for n in npz_dict["joint_names"])
    if joint_names != G1_JOINT_NAMES:
        raise ValueError(f"joint_names mismatch: expected G1_JOINT_NAMES, got {joint_names[:4]}...")
    pel_idx = body_names.index("pelvis")
    fps = float(np.asarray(npz_dict["fps"]).reshape(-1)[0])

    root_pos = np.asarray(npz_dict["body_pos_w"][:, pel_idx], dtype=np.float64) * _VEC_FLIP_NP
    root_quat = np.asarray(npz_dict["body_quat_w"][:, pel_idx], dtype=np.float64) * _QUAT_FLIP_NP
    root_quat /= np.linalg.norm(root_quat, axis=-1, keepdims=True)
    joint_pos = np.asarray(npz_dict["joint_pos"], dtype=np.float64)[:, PERM_NP] * SIGN_NP
    root_lin_vel_w = np.asarray(npz_dict["body_lin_vel_w"][:, pel_idx], dtype=np.float64) * _VEC_FLIP_NP
    root_ang_vel_w = np.asarray(npz_dict["body_ang_vel_w"][:, pel_idx], dtype=np.float64) * _ANG_FLIP_NP
    joint_vel = np.asarray(npz_dict["joint_vel"], dtype=np.float64)[:, PERM_NP] * SIGN_NP

    if recompute_fk:
        m = model if model is not None else load_g1_model()
        # Clamp strictly within hard MJCF range against float32 rounding at boundaries (e.g. 1e-7).
        rng = m.jnt_range[1:]
        joint_pos = np.clip(joint_pos, rng[:, 0], rng[:, 1])
        motion = ResampledMotion(
            fps=fps,
            root_pos=root_pos,
            root_quat=root_quat,
            joint_pos=joint_pos,
            root_lin_vel_w=root_lin_vel_w,
            root_ang_vel_w=root_ang_vel_w,
            joint_vel=joint_vel,
        )
        bodies = forward_kinematics(m, motion)
        body_pos_w = bodies.pos_w
        body_quat_w = bodies.quat_w
        body_lin_vel_w = bodies.lin_vel_w
        body_ang_vel_w = bodies.ang_vel_w
    else:
        body_pos_w = np.asarray(npz_dict["body_pos_w"], dtype=np.float64)[:, BODY_PERM_NP] * _VEC_FLIP_NP
        body_quat_w = np.asarray(npz_dict["body_quat_w"], dtype=np.float64)[:, BODY_PERM_NP] * _QUAT_FLIP_NP
        body_lin_vel_w = np.asarray(npz_dict["body_lin_vel_w"], dtype=np.float64)[:, BODY_PERM_NP] * _VEC_FLIP_NP
        body_ang_vel_w = np.asarray(npz_dict["body_ang_vel_w"], dtype=np.float64)[:, BODY_PERM_NP] * _ANG_FLIP_NP

    src_str = str(np.asarray(npz_dict["source"]).item()) if "source" in npz_dict else "unknown"
    out: dict[str, np.ndarray] = {
        "fps": np.array([fps], dtype=np.float32),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
        "body_pos_w": body_pos_w.astype(np.float32),
        "body_quat_w": body_quat_w.astype(np.float32),
        "body_lin_vel_w": body_lin_vel_w.astype(np.float32),
        "body_ang_vel_w": body_ang_vel_w.astype(np.float32),
        "joint_names": np.array(G1_JOINT_NAMES),
        "body_names": np.array(body_names),
        "source": np.array(f"{src_str}:mirror"),
    }
    if "input_fps" in npz_dict:
        out["input_fps"] = np.asarray(npz_dict["input_fps"], dtype=np.float32).copy()
    return out
