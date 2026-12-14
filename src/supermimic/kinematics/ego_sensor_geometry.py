"""Shared G1 head sensor geometry and degradation parameters."""

import math
from dataclasses import dataclass

import numpy as np

EGO_RAYCAST_GEOM_GROUP = 4


def rpy_extrinsic_xyz_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Extrinsic XYZ (== intrinsic ZYX) rotation ``R_z(yaw) @ R_y(pitch) @ R_x(roll)`` (§3.2)."""
    cr, sr = math.cos(float(roll)), math.sin(float(roll))
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    cy, sy = math.cos(float(yaw)), math.sin(float(yaw))

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


@dataclass(frozen=True)
class G1HeadSensorMountCfg:
    """Unitree G1 EDU head dual-sensor extrinsic & FOV specification (§3.2).

    Positions are specified relative to ``g1_29dof.xml`` ``torso_link`` (automatically
    compensated by ``+0.010 m`` when attached to ``mjlab/g1.xml`` ``torso_link``).
    Euler angles follow right-handed extrinsic XYZ ``R_z(yaw) @ R_y(pitch) @ R_x(roll)``
    with ``+X`` forward, ``+Y`` left, ``+Z`` up, and ``+pitch`` nose-down.
    """

    parent_body: str = "torso_link"

    # RealSense D435i (forward-downward depth camera)
    d435_pos: tuple[float, float, float] = (0.058, 0.018, 0.420)
    d435_rpy: tuple[float, float, float] = (0.0, 0.831, 0.0)  # +47.6 deg downward pitch
    d435_fov_h_deg: float = 87.0
    d435_fov_v_deg: float = 58.0
    d435_range_m: tuple[float, float] = (0.30, 3.50)
    d435_res_wh: tuple[int, int] = (48, 36)  # 1,728 rays (lightweight option: 32x24)
    d435_hz: float = 30.0

    # Livox Mid-360 (360 deg LiDAR, inverted by default on Unitree G1 EDU: roll = pi)
    mid360_pos: tuple[float, float, float] = (0.000, 0.000, 0.406)
    mid360_inverted: bool = True
    mid360_pitch_rad: float = 0.040  # +2.3 deg forward pitch
    mid360_yaw_rad: float = 0.0
    mid360_sensor_el_deg: tuple[float, float] = (-7.0, 52.0)  # maps to [-52, +7] deg when inverted
    mid360_range_m: tuple[float, float] = (0.15, 5.00)
    mid360_rings_az: tuple[int, int] = (12, 90)  # 1,080 rays
    mid360_hz: float = 10.0

    # Geom group self-occlusion isolation (§3.2)
    include_robot_arms: bool = False

    @property
    def mid360_rpy(self) -> tuple[float, float, float]:
        roll = math.pi if self.mid360_inverted else 0.0
        return (roll, float(self.mid360_pitch_rad), float(self.mid360_yaw_rad))

    def geomgroup_mask(self) -> np.ndarray:
        mask = np.zeros(6, dtype=np.uint8)
        mask[EGO_RAYCAST_GEOM_GROUP] = np.uint8(1)
        if self.include_robot_arms:
            mask[0] = np.uint8(1)
        return mask


@dataclass(frozen=True)
class SensorDegradationCfg:
    """Optional Sim2Real sensor degradation domain randomization (§3.5)."""

    enabled: bool = False
    mount_rp_bias_deg: float = 2.5
    mount_yaw_bias_deg: float = 1.5
    mount_pos_bias_m: float = 0.02
    frame_vib_deg: float = 0.3
    d435_noise_c0_m: float = 0.005
    d435_noise_c2_m: float = 0.008
    d435_hole_frac_range: tuple[float, float] = (0.05, 0.15)
    d435_edge_fly_prob: float = 0.20
    d435_edge_fly_amp_m: float = 0.15
    mid360_noise_std_m: float = 0.02
    mid360_drop_frac_range: tuple[float, float] = (0.05, 0.15)
    mid360_thin_pillar_radius_m: float = 0.04
    mid360_thin_pillar_miss_prob: float = 0.15
    d435_delay_range_s: tuple[float, float] = (0.020, 0.060)
    mid360_delay_range_s: tuple[float, float] = (0.040, 0.100)


def d435_unit_rays(width: int, height: int, fov_h_deg: float, fov_v_deg: float) -> np.ndarray:
    """Build pinhole camera unit ray directions ``(W*H, 3)`` in sensor frame (``+X`` forward, ``+Y`` left, ``+Z`` up)."""
    tan_h = math.tan(0.5 * math.radians(float(fov_h_deg)))
    tan_v = math.tan(0.5 * math.radians(float(fov_v_deg)))
    # Horizontal u in [-1, +1] left-to-right -> y_sensor = -u * tan_h (+Y is left)
    u = (np.arange(width, dtype=np.float64) + 0.5) / float(width) * 2.0 - 1.0
    # Vertical v in [-1, +1] top-to-bottom -> z_sensor = -v * tan_v (+Z is up)
    v = (np.arange(height, dtype=np.float64) + 0.5) / float(height) * 2.0 - 1.0
    uu, vv = np.meshgrid(u, v, indexing="xy")  # (H, W)
    dirs = np.stack(
        [
            np.ones_like(uu),
            -uu * tan_h,
            -vv * tan_v,
        ],
        axis=-1,
    ).reshape(-1, 3)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs / np.maximum(norms, 1e-12)


def mid360_unit_rays(
    n_rings: int,
    n_azimuth: int,
    el_min_deg: float,
    el_max_deg: float,
) -> np.ndarray:
    """Build spherical LiDAR unit ray directions ``(n_rings*n_azimuth, 3)`` in sensor frame."""
    els = np.radians(
        np.linspace(float(el_min_deg), float(el_max_deg), int(n_rings), dtype=np.float64)
    )
    azs = np.linspace(-math.pi, math.pi, int(n_azimuth), endpoint=False, dtype=np.float64)
    ee, aa = np.meshgrid(els, azs, indexing="ij")  # (R, A)
    ce = np.cos(ee)
    dirs = np.stack(
        [
            ce * np.cos(aa),
            ce * np.sin(aa),
            np.sin(ee),
        ],
        axis=-1,
    ).reshape(-1, 3)
    return dirs
