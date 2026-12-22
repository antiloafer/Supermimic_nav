"""Studio-quality architectural visualization & Depth-Aware Holographic Ghost compositor
for ``sim2sim.py --cmd footstep`` and ``scripts/render_footstep_studio.py``.

Strictly zero ``torch`` / ``mjlab`` imports so ``scripts/deploy/sim2sim.py`` passes
``test_sim2sim_zero_torch_import_isolation``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import sim_sensors as ss
from PIL import Image, ImageDraw, ImageFont

from supermimic.deploy.stance_estimator import (
    FOOT_LEFT,
    FOOT_RIGHT,
    MODE_L_SWING,
    MODE_R_SWING,
    g1_leg_fk_np,
    g1_leg_jacobian_np,
)
from supermimic.planner.ego_grid import (
    EGO_GRID_X_MAX,
    EGO_GRID_X_MIN,
    EGO_GRID_Y_MAX,
    EGO_GRID_Y_MIN,
)
from supermimic.planner.types import (
    G1_LOW_OBS_HEIGHT_MAX,
    DynamicObstacleTube,
    FootstepTarget,
    world_to_local_pose_np,
)

LOCKED_WAIST_JOINTS: tuple[str, ...] = ("waist_roll_joint", "waist_pitch_joint")

# Minimalist Architectural Color Palette (pure neutral achromatic white/gray studio + pastel-orange dynamics)
ARCH_SKY_TOP = (0.74, 0.74, 0.74)
ARCH_SKY_HORIZON = (0.92, 0.92, 0.92)
ARCH_FOG_RGBA = (0.90, 0.90, 0.90, 1.0)
ARCH_FLOOR_BASE_U8 = (212, 212, 212)
ARCH_FLOOR_SUB_U8 = (190, 190, 190)
ARCH_FLOOR_MAJ_U8 = (164, 164, 164)

ARCH_ROBOT_WHITE = (0.94, 0.94, 0.94, 1.0)
ARCH_ROBOT_CHARCOAL = (0.15, 0.15, 0.15, 1.0)
ARCH_OBS_TALL = (0.98, 0.98, 0.98, 1.0)
ARCH_OBS_LOW = (0.98, 0.98, 0.98, 1.0)
ARCH_OBS_DYNAMIC = (1.00, 0.71, 0.42, 1.0)

ARCH_PATH_RGBA = (0.12, 0.66, 0.58, 0.48)
ARCH_LEFT_RGB = (0.16, 0.63, 0.96)
ARCH_RIGHT_RGB = (0.94, 0.50, 0.17)
ARCH_GOAL_RGBA = (0.16, 0.74, 0.48, 0.62)


@dataclass
class FootstepVisConfig:
    style: str = "studio"  # "studio" | "legacy"
    ghosts: str = "wm_horizon"  # "wm_horizon" | "wm_compare" | "future" | "plan_ik" | "off"
    hud: str = "full"  # "full" | "minimal" | "none"
    camera: str = "follow_3q"  # "follow_3q" | "fixed"
    occluded_alpha: float = 0.10
    world_model_npz: Path | None = None
    wm_steps: tuple[int, int] = (18, 36)  # +0.36s, +0.72s @ 50 Hz
    wm_every: int = 1
    vis_raycast: bool = False
    raycast_style: str = "contours"  # "contours" | "rays" | "fov" | "dots"
    save_traj: bool = True
    title: str | None = None
    width: int = 1280
    height: int = 720
    fps: int = 25


def format_profile_title(profile_name: str) -> str:
    special = {
        "ego_random_forest": "Sparse Forest",
        "ego_dense_cylinders": "Dense Cylinders",
        "ego_dynamic_crowd": "Dynamic Crowd",
        "ego_slalom_pillars": "Slalom Pillars",
        "ego_narrow_gates": "Narrow Gates",
        "ego_wall_box_gen": "Corridor Walls",
        "ego_inplace_turn": "In-Place Turn",
        "ego_lateral_strafe": "Lateral Strafe",
        "ego_backward_escape": "Backward Escape",
    }
    if profile_name in special:
        return special[profile_name]
    cleaned = profile_name.replace("ego_", "").replace("path_", "").replace("_", " ").strip()
    return cleaned.title() if cleaned else "Footstep Eval"


def _make_studio_grid_texture_bytes(size: int = 512) -> bytes:
    """Create a crisp architectural floor texture (0.25 m sub-grid, 1.0 m major grid)."""
    img = np.empty((size, size, 3), dtype=np.uint8)
    img[:, :] = ARCH_FLOOR_BASE_U8
    sub_step = size // 4
    for i in range(1, 4):
        p = i * sub_step
        img[max(0, p - 1) : min(size, p + 1), :, :] = ARCH_FLOOR_SUB_U8
        img[:, max(0, p - 1) : min(size, p + 1), :] = ARCH_FLOOR_SUB_U8
    img[:3, :, :] = ARCH_FLOOR_MAJ_U8
    img[-2:, :, :] = ARCH_FLOOR_MAJ_U8
    img[:, :3, :] = ARCH_FLOOR_MAJ_U8
    img[:, -2:, :] = ARCH_FLOOR_MAJ_U8
    return img.tobytes()


def _delete_locked_waist_from_spec(spec: mujoco.MjSpec) -> None:
    for a in list(spec.actuators):
        if (a.target or "").split("/")[-1] in LOCKED_WAIST_JOINTS:
            spec.delete(a)
    for s in list(spec.sensors):
        if (s.objname or "").split("/")[-1] in LOCKED_WAIST_JOINTS:
            spec.delete(s)
    for k in list(spec.keys):
        spec.delete(k)
    for j in list(spec.joints):
        if (j.name or "").split("/")[-1] in LOCKED_WAIST_JOINTS:
            spec.delete(j)


def _apply_architectural_materials(
    model: mujoco.MjModel,
    ego_obstacles: Sequence[ss.EgoSceneObstacle] | None,
) -> None:
    obs_by_name: dict[str, ss.EgoSceneObstacle] = {}
    if ego_obstacles:
        for idx, ob in enumerate(ego_obstacles):
            gname = ob.name if ob.name.startswith("ego_obs_") else f"ego_obs_{idx:02d}_{ob.name}"
            obs_by_name[gname] = ob

    for gid in range(int(model.ngeom)):
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").split("/")[-1]
        if gname.startswith("ego_obs_"):
            ob = obs_by_name.get(gname)
            if ob is not None:
                if ob.is_dynamic:
                    model.geom_rgba[gid] = ARCH_OBS_DYNAMIC
                elif ob.height <= G1_LOW_OBS_HEIGHT_MAX + 1e-6:
                    model.geom_rgba[gid] = ARCH_OBS_LOW
                else:
                    model.geom_rgba[gid] = ARCH_OBS_TALL
            else:
                model.geom_rgba[gid] = ARCH_OBS_TALL
        elif model.geom_group[gid] == 1 and model.geom_bodyid[gid] > 0:
            rgba = model.geom_rgba[gid]
            if float(np.max(rgba[:3])) > 0.45:
                model.geom_rgba[gid] = ARCH_ROBOT_WHITE
            else:
                model.geom_rgba[gid] = ARCH_ROBOT_CHARCOAL


def build_studio_models(
    unitree_scene_xml: Path,
    *,
    width: int = 1280,
    height: int = 720,
    lock: bool = False,
    ego_obstacles: Sequence[ss.EgoSceneObstacle] | None = None,
    waist_roll_range: float | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjModel, int]:
    """Build isolated studio visual model ``m_vis`` and robot-only ``m_ghost``.

    Returns ``(m_vis, m_ghost, key_light_id)``.
    """
    spec = mujoco.MjSpec.from_file(str(unitree_scene_xml))
    if lock:
        _delete_locked_waist_from_spec(spec)
    elif waist_roll_range is not None:
        for j in spec.joints:
            if (j.name or "").split("/")[-1] == "waist_roll_joint":
                j.range = [-float(waist_roll_range), float(waist_roll_range)]

    # Clear existing lights/skybox textures/floor material cleanly
    for lt in list(spec.lights):
        spec.delete(lt)
    for tx in list(spec.textures):
        if tx.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX or (tx.name or "") in ("groundplane", "grid"):
            spec.delete(tx)
    for mt in list(spec.materials):
        if (mt.name or "") in ("groundplane", "grid"):
            spec.delete(mt)

    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), int(width))
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), int(height))
    spec.visual.global_.fovy = 34.0
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.numslices = 64
    spec.visual.quality.numstacks = 32
    spec.visual.map.znear = 0.08
    spec.visual.map.zfar = 55.0
    spec.visual.map.shadowscale = 0.50
    spec.visual.map.shadowclip = 3.5
    spec.visual.map.fogstart = 8.0
    spec.visual.map.fogend = 24.0
    spec.visual.map.haze = 0.12
    spec.visual.rgba.fog = list(ARCH_FOG_RGBA)
    spec.visual.rgba.haze = list(ARCH_FOG_RGBA)
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.32, 0.32, 0.32]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]

    sky = spec.add_texture(name="studio_sky")
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = list(ARCH_SKY_TOP)
    sky.rgb2 = list(ARCH_SKY_HORIZON)
    sky.width = 512
    sky.height = 3072

    tex = spec.add_texture(name="studio_grid")
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    tex.width = 512
    tex.height = 512
    tex.nchannel = 3
    tex.data = _make_studio_grid_texture_bytes(512)

    mat = spec.add_material(name="studio_floor_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_grid"
    mat.texrepeat = [1.0, 1.0]
    mat.texuniform = True
    mat.reflectance = 0.025
    mat.roughness = 0.78
    mat.specular = 0.10

    for g in spec.geoms:
        if (g.name or "").split("/")[-1] == "floor":
            g.material = "studio_floor_mat"
            g.rgba = [1.0, 1.0, 1.0, 1.0]
            g.group = ss.EGO_RAYCAST_GEOM_GROUP

    # Four-point achromatic white studio lighting (high soft ambient keeps white & pastel-orange faces bright)
    spec.worldbody.add_light(
        name="studio_key",
        pos=[2.0, -2.5, 9.0],
        dir=[-0.25, 0.30, -0.92],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=True,
        diffuse=[0.30, 0.30, 0.30],
        specular=[0.16, 0.16, 0.16],
    )
    spec.worldbody.add_light(
        name="studio_overhead_spot",
        pos=[-1.8, 2.2, 6.2],
        dir=[0.24, -0.28, -0.93],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        castshadow=False,
        cutoff=55.0,
        exponent=1.8,
        attenuation=[1.0, 0.02, 0.0],
        diffuse=[0.12, 0.12, 0.12],
        specular=[0.18, 0.18, 0.18],
    )
    spec.worldbody.add_light(
        name="studio_fill",
        pos=[-4.5, 3.0, 5.5],
        dir=[0.55, -0.35, -0.75],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
        diffuse=[0.22, 0.22, 0.22],
        specular=[0.03, 0.03, 0.03],
    )
    spec.worldbody.add_light(
        name="studio_rim",
        pos=[5.0, 4.5, 4.0],
        dir=[-0.60, -0.55, -0.55],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
        diffuse=[0.16, 0.16, 0.16],
        specular=[0.14, 0.14, 0.14],
    )

    if ego_obstacles:
        ss.inject_obstacles_into_spec(spec, ego_obstacles)

    # Dynamic ground BEV perception pad (appended last so obstacle mocap indices stay 0..n_obs-1).
    bev_tex = spec.add_texture(name="bev_pad_tex")
    bev_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    bev_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    bev_tex.width = 256
    bev_tex.height = 256
    bev_tex.nchannel = 3
    bev_tex.data = np.full((256, 256, 3), (170, 214, 220), dtype=np.uint8).tobytes()

    bev_mat = spec.add_material(name="bev_pad_mat")
    bev_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "bev_pad_tex"
    bev_mat.texrepeat = [1.0, 1.0]
    bev_mat.rgba = [1.0, 1.0, 1.0, 1.0]
    bev_mat.specular = 0.08
    bev_mat.roughness = 0.80
    bev_mat.emission = 0.0

    bev_body = spec.worldbody.add_body(
        name="bev_pad_body",
        mocap=True,
        pos=[0.0, 0.0, -5.0],
    )
    bev_body.add_geom(
        name="bev_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[
            0.5 * (EGO_GRID_X_MAX - EGO_GRID_X_MIN),
            0.5 * (EGO_GRID_Y_MAX - EGO_GRID_Y_MIN),
            0.0004,
        ],
        material="bev_pad_mat",
        contype=0,
        conaffinity=0,
        group=1,
    )

    m_vis = spec.compile()
    _apply_architectural_materials(m_vis, ego_obstacles)
    key_light_id = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_LIGHT, "studio_key")

    # Build isolated robot-only model m_ghost for crisp depth-aware holographic rendering
    g1_xml = unitree_scene_xml.parent / "g1_29dof.xml"
    g_spec = mujoco.MjSpec.from_file(str(g1_xml))
    if lock:
        _delete_locked_waist_from_spec(g_spec)
    g_spec.visual.global_.offwidth = max(int(g_spec.visual.global_.offwidth), int(width))
    g_spec.visual.global_.offheight = max(int(g_spec.visual.global_.offheight), int(height))
    g_spec.visual.global_.fovy = 34.0
    g_spec.visual.quality.offsamples = 8
    g_spec.visual.map.znear = 0.08
    g_spec.visual.map.zfar = 55.0
    g_spec.visual.headlight.ambient = [0.35, 0.42, 0.50]
    g_spec.visual.headlight.diffuse = [0.65, 0.72, 0.80]
    g_spec.visual.headlight.specular = [0.30, 0.35, 0.40]
    g_spec.worldbody.add_light(
        name="ghost_key",
        pos=[3.0, 3.5, 6.0],
        dir=[-0.4, -0.45, -0.8],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
        diffuse=[0.75, 0.82, 0.90],
        specular=[0.25, 0.30, 0.35],
    )
    m_ghost = g_spec.compile()
    for gid in range(int(m_ghost.ngeom)):
        if m_ghost.geom_group[gid] == 1 and m_ghost.geom_bodyid[gid] > 0:
            rgba = m_ghost.geom_rgba[gid]
            if float(np.max(rgba[:3])) > 0.45:
                m_ghost.geom_rgba[gid] = [0.95, 0.98, 1.0, 1.0]
            else:
                m_ghost.geom_rgba[gid] = [0.55, 0.74, 0.94, 1.0]

    return m_vis, m_ghost, int(key_light_id)


def update_studio_lights(
    model_vis: mujoco.MjModel,
    look_xy: Sequence[float],
    *,
    key_light_id: int = -1,
    spot_light_id: int = -1,
) -> None:
    """Keep tracking key & overhead softbox spot lights centered around the robot look target."""
    lx, ly = float(look_xy[0]), float(look_xy[1])
    if key_light_id < 0:
        key_light_id = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_LIGHT, "studio_key"))
    if spot_light_id < 0:
        spot_light_id = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_LIGHT, "studio_overhead_spot"))
    if key_light_id >= 0:
        model_vis.light_pos[key_light_id] = [lx + 2.0, ly - 2.5, 9.0]
    if spot_light_id >= 0:
        model_vis.light_pos[spot_light_id] = [lx - 1.8, ly + 2.2, 6.2]


def qpos36_to_model_qpos(
    qpos36: np.ndarray,
    model_vis: mujoco.MjModel,
    joint_names: Sequence[str],
    qadr: np.ndarray,
    live_mask: np.ndarray,
    fq: int,
) -> np.ndarray:
    """Map canonical 36-D ``[root_pos(3), root_quat(4), q_motor(29)]`` to ``model_vis`` ``qpos``."""
    if model_vis.nq == 36 and bool(np.all(live_mask)) and int(fq) == 0:
        return np.asarray(qpos36, dtype=np.float64).copy()
    out = np.zeros(model_vis.nq, dtype=np.float64)
    out[fq : fq + 3] = qpos36[:3]
    out[fq + 3 : fq + 7] = qpos36[3:7]
    q_m = np.asarray(qpos36[7:36], dtype=np.float64)
    out[qadr] = q_m[live_mask]
    return out


def camera_world_pos(cam: mujoco.MjvCamera) -> np.ndarray:
    """Compute the mono/cyclops world position of a MuJoCo ``mjCAMERA_FREE`` camera."""
    az = math.radians(float(cam.azimuth))
    el = math.radians(float(cam.elevation))
    ce = math.cos(el)
    se = math.sin(el)
    # MuJoCo free camera looks along +[cos(el)*cos(az), cos(el)*sin(az), sin(el)]
    fwd = np.array([ce * math.cos(az), ce * math.sin(az), se], dtype=np.float64)
    return np.asarray(cam.lookat, dtype=np.float64) - float(cam.distance) * fwd


class SmartFollowCamera:
    """Smooth 3/4 tracking camera with fixed elevation and distance.

    Line-of-sight occlusion is handled by ``ObstacleOcclusionFader`` rather than
    tilting or zooming the camera.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        mode: str = "follow_3q",
        distance: float = 4.4,
        elevation: float = -18.0,
        azimuth_offset_deg: float = 68.0,
        fixed_azimuth_deg: float = 72.0,
    ) -> None:
        self.model = model
        self.mode = mode
        self.base_distance = float(distance)
        self.base_elevation = float(elevation)
        self.azimuth_offset_deg = float(azimuth_offset_deg)
        self.fixed_azimuth_deg = float(fixed_azimuth_deg)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth = float(fixed_azimuth_deg)
        self.cam.elevation = float(elevation)
        self.cam.distance = float(distance)
        self._look: np.ndarray | None = None
        self._yaw_smooth: float | None = None

    @staticmethod
    def _wrap_deg(a: float) -> float:
        return (a + 180.0) % 360.0 - 180.0

    def update(self, data: mujoco.MjData, pelvis_pos: np.ndarray, pelvis_yaw: float) -> mujoco.MjvCamera:
        del data
        if self._yaw_smooth is None:
            self._yaw_smooth = float(pelvis_yaw)
        else:
            dy = math.atan2(math.sin(pelvis_yaw - self._yaw_smooth), math.cos(pelvis_yaw - self._yaw_smooth))
            self._yaw_smooth += 0.08 * dy

        # Slight forward lead so robot + 2 forward holographic ghosts sit balanced in frame
        fwd = np.array([math.cos(self._yaw_smooth), math.sin(self._yaw_smooth), 0.0], dtype=np.float64)
        target = np.array([float(pelvis_pos[0]), float(pelvis_pos[1]), 0.72], dtype=np.float64) + 0.30 * fwd
        self._look = target if self._look is None else (0.82 * self._look + 0.18 * target)
        self.cam.lookat[:] = self._look

        if self.mode == "follow_3q":
            az_target = math.degrees(self._yaw_smooth) + self.azimuth_offset_deg
            diff_az = self._wrap_deg(az_target - self.cam.azimuth)
            self.cam.azimuth += 0.10 * diff_az
        else:
            self.cam.azimuth = self.fixed_azimuth_deg

        self.cam.elevation = self.base_elevation
        self.cam.distance = self.base_distance
        return self.cam


_OCCLUSION_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "torso_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
# Local offsets in torso_link frame covering chest center, head center, and head top (g1_29dof.xml).
_TORSO_ENVELOPE_OFFSETS_M = np.array(
    [
        [0.0, 0.0, 0.14],
        [0.0, 0.0, 0.37],
        [0.0, 0.0, 0.48],
    ],
    dtype=np.float64,
)


def _segment_hits_cylinder_local(
    a: np.ndarray,
    v: np.ndarray,
    radius: float,
    half_height: float,
    t_max: float,
) -> np.ndarray:
    """Exact intersection of segments ``a + t*v`` (``t in [0, t_max]``) with local Z-aligned cylinder.

    ``a`` and ``v`` have shape ``(N, 3)``; returns boolean mask ``(N,)``.
    """
    vz = v[:, 2]
    az = a[:, 2]
    nz_vz = np.abs(vz) > 1e-12
    safe_vz = np.where(nz_vz, vz, 1.0)
    tz0 = (-half_height - az) / safe_vz
    tz1 = (half_height - az) / safe_vz
    t0 = np.where(nz_vz, np.maximum(0.0, np.minimum(tz0, tz1)), 0.0)
    t1 = np.where(nz_vz, np.minimum(t_max, np.maximum(tz0, tz1)), np.where(np.abs(az) <= half_height, t_max, -1.0))
    ok = t0 <= t1

    ax, ay = a[:, 0], a[:, 1]
    vx, vy = v[:, 0], v[:, 1]
    a2 = vx * vx + vy * vy
    nz_a2 = a2 > 1e-12
    safe_a2 = np.where(nz_a2, a2, 1.0)
    t_star = np.where(nz_a2, -(ax * vx + ay * vy) / safe_a2, t0)
    t_star = np.clip(t_star, t0, np.maximum(t0, t1))
    px = ax + t_star * vx
    py = ay + t_star * vy
    return ok & ((px * px + py * py) <= radius * radius)


def _segment_hits_box_local(
    a: np.ndarray,
    v: np.ndarray,
    half_extents: np.ndarray,
    t_max: float,
) -> np.ndarray:
    """Exact slab intersection of segments ``a + t*v`` (``t in [0, t_max]``) with local AABB.

    ``a`` and ``v`` have shape ``(N, 3)``; returns boolean mask ``(N,)``.
    """
    t0 = np.zeros(a.shape[0], dtype=np.float64)
    t1 = np.full(a.shape[0], t_max, dtype=np.float64)
    for k in range(3):
        hk = float(half_extents[k])
        ak = a[:, k]
        vk = v[:, k]
        nz = np.abs(vk) > 1e-12
        safe_v = np.where(nz, vk, 1.0)
        ta = (-hk - ak) / safe_v
        tb = (hk - ak) / safe_v
        t0 = np.where(nz, np.maximum(t0, np.minimum(ta, tb)), t0)
        t1 = np.where(nz, np.minimum(t1, np.maximum(ta, tb)), np.where(np.abs(ak) <= hk, t1, -1.0))
    return t0 <= t1


class ObstacleOcclusionFader:
    """Fade ``ego_obs_*`` geoms that occlude the robot body from the camera on ``m_vis`` only."""

    def __init__(
        self,
        model_vis: mujoco.MjModel,
        *,
        occluded_alpha: float = 0.10,
        tau_fade_out_s: float = 0.045,
        tau_fade_in_s: float = 0.14,
        pad_xy_m: float = 0.04,
        pad_z_m: float = 0.02,
        t_max: float = 0.995,
    ) -> None:
        self.model = model_vis
        self.occluded_alpha = float(np.clip(occluded_alpha, 0.0, 1.0))
        self.tau_fade_out_s = max(1e-4, float(tau_fade_out_s))
        self.tau_fade_in_s = max(1e-4, float(tau_fade_in_s))
        self.pad_xy_m = max(0.0, float(pad_xy_m))
        self.pad_z_m = max(0.0, float(pad_z_m))
        self.t_max = float(t_max)

        obs_ids: list[int] = []
        for gid in range(int(model_vis.ngeom)):
            gname = (mujoco.mj_id2name(model_vis, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").split("/")[-1]
            if gname.startswith("ego_obs_"):
                obs_ids.append(gid)
        self.obs_geom_ids = np.asarray(obs_ids, dtype=np.int32)
        self._base_alpha = np.asarray(
            [float(model_vis.geom_rgba[gid, 3]) for gid in obs_ids],
            dtype=np.float64,
        )
        self._cur_alpha = self._base_alpha.copy()
        self._geom_types = np.asarray([int(model_vis.geom_type[gid]) for gid in obs_ids], dtype=np.int32)
        self._geom_sizes = np.asarray([model_vis.geom_size[gid].copy() for gid in obs_ids], dtype=np.float64).reshape(-1, 3)

        self._body_ids: list[int] = []
        for bname in _OCCLUSION_BODY_NAMES:
            bid = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_BODY, bname))
            if bid >= 0:
                self._body_ids.append(bid)
        self._torso_body_id = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_BODY, "torso_link"))
        self._last_time_s: float | None = None
        self.occluding_geom_ids: set[int] = set()

    def reset(self) -> None:
        self._cur_alpha[:] = self._base_alpha
        for gid, a0 in zip(self.obs_geom_ids, self._base_alpha, strict=True):
            self.model.geom_rgba[int(gid), 3] = float(a0)
        self._last_time_s = None
        self.occluding_geom_ids.clear()

    def _robot_envelope_points(self, data_vis: mujoco.MjData, cam: mujoco.MjvCamera) -> np.ndarray:
        pts = [np.asarray(data_vis.xpos[bid], dtype=np.float64) for bid in self._body_ids]
        if self._torso_body_id >= 0:
            t_pos = np.asarray(data_vis.xpos[self._torso_body_id], dtype=np.float64)
            t_rot = np.asarray(data_vis.xmat[self._torso_body_id], dtype=np.float64).reshape(3, 3)
            for off in _TORSO_ENVELOPE_OFFSETS_M:
                pts.append(t_pos + t_rot @ off)
        if not pts:
            return np.asarray(cam.lookat, dtype=np.float64).reshape(1, 3)
        return np.stack(pts, axis=0)

    def update(
        self,
        data_vis: mujoco.MjData,
        cam: mujoco.MjvCamera,
        *,
        sim_time: float | None = None,
    ) -> set[int]:
        if self.obs_geom_ids.size == 0:
            self.occluding_geom_ids.clear()
            return self.occluding_geom_ids

        cam_pos = camera_world_pos(cam)
        tgt_pts = self._robot_envelope_points(data_vis, cam)
        d_world = tgt_pts - cam_pos[None, :]  # (K, 3)

        occluded_now: set[int] = set()
        cyl_t = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        box_t = int(mujoco.mjtGeom.mjGEOM_BOX)
        for idx, gid_i in enumerate(self.obs_geom_ids):
            gid = int(gid_i)
            c = np.asarray(data_vis.geom_xpos[gid], dtype=np.float64)
            rot = np.asarray(data_vis.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            a_loc = (cam_pos - c) @ rot  # (3,)
            a_rep = np.broadcast_to(a_loc, (tgt_pts.shape[0], 3))
            v_loc = d_world @ rot  # (K, 3)
            gtype = int(self._geom_types[idx])
            sz = self._geom_sizes[idx]
            if gtype == cyl_t:
                hit = _segment_hits_cylinder_local(
                    a_rep,
                    v_loc,
                    radius=float(sz[0]) + self.pad_xy_m,
                    half_height=float(sz[1]) + self.pad_z_m,
                    t_max=self.t_max,
                )
            elif gtype == box_t:
                he = np.array([sz[0] + self.pad_xy_m, sz[1] + self.pad_xy_m, sz[2] + self.pad_z_m], dtype=np.float64)
                hit = _segment_hits_box_local(a_rep, v_loc, he, t_max=self.t_max)
            else:
                # Bounding-sphere fallback for non-cylinder/non-box obstacle geoms
                rad = float(np.max(sz)) + self.pad_xy_m
                vv = np.sum(v_loc * v_loc, axis=1)
                safe_vv = np.where(vv > 1e-12, vv, 1.0)
                t_s = np.clip(-np.sum(a_rep * v_loc, axis=1) / safe_vv, 0.0, self.t_max)
                closest = a_rep + t_s[:, None] * v_loc
                hit = np.sum(closest * closest, axis=1) <= rad * rad
            if bool(np.any(hit)):
                occluded_now.add(gid)

        t_now = float(data_vis.time if sim_time is None else sim_time)
        if self._last_time_s is None:
            dt = None
        else:
            dt = max(1e-3, t_now - self._last_time_s) if t_now > self._last_time_s else 0.04
        self._last_time_s = t_now

        k_out = 1.0 if dt is None else (1.0 - math.exp(-dt / self.tau_fade_out_s))
        k_in = 1.0 if dt is None else (1.0 - math.exp(-dt / self.tau_fade_in_s))

        for idx, gid_i in enumerate(self.obs_geom_ids):
            gid = int(gid_i)
            base_a = float(self._base_alpha[idx])
            if gid in occluded_now:
                target_a = min(base_a, self.occluded_alpha)
                cur_a = float(self._cur_alpha[idx])
                next_a = cur_a + k_out * (target_a - cur_a)
            else:
                target_a = base_a
                cur_a = float(self._cur_alpha[idx])
                next_a = cur_a + k_in * (target_a - cur_a)
            if abs(next_a - base_a) < 0.005:
                next_a = base_a
            self._cur_alpha[idx] = next_a
            self.model.geom_rgba[gid, 3] = float(next_a)

        self.occluding_geom_ids = occluded_now
        return self.occluding_geom_ids


@dataclass
class GhostPoseSpec:
    qpos: np.ndarray
    alpha: float = 0.42
    risk: float = 0.0  # 0.0 = healthy cyan-blue, >= 0.35 shifts smoothly toward amber/coral warning


class HolographicGhostCompositor:
    """Multi-pass depth-aware Fresnel holographic ghost renderer."""

    def __init__(
        self,
        m_vis: mujoco.MjModel,
        m_ghost: mujoco.MjModel,
        *,
        width: int,
        height: int,
    ) -> None:
        self.m_vis = m_vis
        self.m_ghost = m_ghost
        self.width = int(width)
        self.height = int(height)
        self.r_base = mujoco.Renderer(m_vis, height=self.height, width=self.width, max_geom=3000)
        self.r_ghost = mujoco.Renderer(m_ghost, height=self.height, width=self.width, max_geom=500)
        self.d_ghost = mujoco.MjData(m_ghost)
        self.opt_base = mujoco.MjvOption()
        self.opt_base.geomgroup[0] = 0
        self.opt_base.geomgroup[1] = 1
        self.opt_base.geomgroup[4] = 1
        self.opt_ghost = mujoco.MjvOption()
        self.opt_ghost.geomgroup[0] = 0
        self.opt_ghost.geomgroup[1] = 1
        self.opt_ghost.geomgroup[4] = 0

        self._far_g = float(m_ghost.vis.map.zfar * m_ghost.stat.extent)

    def close(self) -> None:
        self.r_base.close()
        self.r_ghost.close()

    def _render_ghost_rgb_and_depth(self, qpos_g: np.ndarray, cam: mujoco.MjvCamera) -> tuple[np.ndarray, np.ndarray]:
        self.d_ghost.qpos[:] = qpos_g[: self.m_ghost.nq]
        mujoco.mj_kinematics(self.m_ghost, self.d_ghost)
        mujoco.mj_camlight(self.m_ghost, self.d_ghost)
        self.r_ghost.update_scene(self.d_ghost, camera=cam, scene_option=self.opt_ghost)
        scn = self.r_ghost.scene
        scn.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
        scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
        scn.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
        self.r_ghost.disable_depth_rendering()
        rgb_g = self.r_ghost.render()
        self.r_ghost.enable_depth_rendering()
        depth_g = self.r_ghost.render()
        self.r_ghost.disable_depth_rendering()
        return rgb_g, depth_g

    def render_frame(
        self,
        d_vis: mujoco.MjData,
        cam: mujoco.MjvCamera,
        ghosts: Sequence[GhostPoseSpec],
        decorate_scene_fn: Any = None,
    ) -> np.ndarray:
        self.r_base.disable_depth_rendering()
        self.r_base.update_scene(d_vis, camera=cam, scene_option=self.opt_base)
        if decorate_scene_fn is not None:
            decorate_scene_fn(self.r_base.scene)
        rgb_base = self.r_base.render()

        if not ghosts:
            return rgb_base

        self.r_base.enable_depth_rendering()
        depth_base = self.r_base.render()
        self.r_base.disable_depth_rendering()

        canvas = rgb_base.astype(np.float32)

        # Render farthest ghosts first so closer ghosts naturally layer on top
        for gp in reversed(ghosts):
            rgb_g, depth_g = self._render_ghost_rgb_and_depth(gp.qpos, cam)
            fg = depth_g < (self._far_g * 0.90)
            if not bool(np.any(fg)):
                continue

            # Bounding box crop to speed up NumPy Fresnel/composite by ~4-6x
            ys, xs = np.nonzero(fg)
            y0 = max(0, int(ys.min()) - 2)
            y1 = min(self.height, int(ys.max()) + 3)
            x0 = max(0, int(xs.min()) - 2)
            x1 = min(self.width, int(xs.max()) + 3)

            fg_c = fg[y0:y1, x0:x1]
            dg_c = depth_g[y0:y1, x0:x1]
            db_c = depth_base[y0:y1, x0:x1]
            rg_c = rgb_g[y0:y1, x0:x1].astype(np.float32)

            # Strict physical 3D occlusion against real robot & architectural obstacles (real robot always wins on coincident stance foot)
            unoccluded = fg_c & (dg_c < db_c - 0.002)
            if not bool(np.any(unoccluded)):
                continue

            # Screen-space depth gradients -> Fresnel rim + internal joint/limb contour edges
            dg_clean = np.where(fg_c, dg_c, np.median(dg_c[fg_c]))
            gy, gx = np.gradient(dg_clean)
            grad_mag = np.hypot(gx, gy)
            # Scale metric depth slope for Fresnel shading across torso/limbs
            nz = 1.0 / np.sqrt(1.0 + (26.0 * grad_mag) ** 2)
            fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 1.6)
            edge = np.clip((grad_mag - 0.016) / 0.045, 0.0, 1.0)

            # Preserve 3D shaded internal robot structure luminance
            lum = (0.299 * rg_c[..., 0] + 0.587 * rg_c[..., 1] + 0.114 * rg_c[..., 2]) / 255.0

            risk_t = float(np.clip((gp.risk - 0.15) / 0.50, 0.0, 1.0))
            core_rgb = np.array(
                [
                    18.0 * (1.0 - risk_t) + 245.0 * risk_t,
                    136.0 * (1.0 - risk_t) + 115.0 * risk_t,
                    255.0 * (1.0 - risk_t) + 65.0 * risk_t,
                ],
                dtype=np.float32,
            )
            rim_rgb = np.array(
                [
                    155.0 * (1.0 - risk_t) + 255.0 * risk_t,
                    232.0 * (1.0 - risk_t) + 215.0 * risk_t,
                    255.0 * (1.0 - risk_t) + 170.0 * risk_t,
                ],
                dtype=np.float32,
            )

            shade = np.clip(0.50 + 0.75 * lum, 0.30, 1.25)[..., None]
            holo_col = core_rgb[None, None, :] * shade
            rim_mix = np.clip(0.58 * fresnel + 0.75 * edge, 0.0, 1.0)[..., None]
            holo_col = holo_col * (1.0 - rim_mix) + rim_rgb[None, None, :] * rim_mix

            alpha = gp.alpha * (0.62 + 0.35 * lum + 0.50 * fresnel + 0.65 * edge)
            alpha = np.where(unoccluded, np.clip(alpha, 0.0, 0.92), 0.0)[..., None]

            patch = canvas[y0:y1, x0:x1]
            glow = (0.20 * gp.alpha) * rim_mix * np.where(unoccluded[..., None], 1.0, 0.0) * rim_rgb[None, None, :]
            canvas[y0:y1, x0:x1] = np.clip(patch * (1.0 - alpha) + holo_col * alpha + glow, 0.0, 255.0)

        return canvas.astype(np.uint8)


def solve_dual_leg_ik_np(
    qpos_base: np.ndarray,
    p_left_target: np.ndarray,
    yaw_left_target: float,
    p_right_target: np.ndarray,
    yaw_right_target: float,
    *,
    swing_foot: int | None = None,
    swing_lift_m: float = 0.0,
    n_iters: int = 8,
    damping: float = 0.04,
) -> np.ndarray:
    """Fast damped least-squares dual-leg IK for ``plan_ik`` ghost poses (pure NumPy)."""
    qpos = np.asarray(qpos_base, dtype=np.float64).copy()
    q_m = qpos[7:36].copy()

    # Center pelvis smoothly over the two foot targets with gentle forward heading
    mid_xy = 0.5 * (p_left_target[:2] + p_right_target[:2])
    mid_yaw = math.atan2(
        math.sin(yaw_left_target) + math.sin(yaw_right_target),
        math.cos(yaw_left_target) + math.cos(yaw_right_target),
    )
    qpos[0] = float(mid_xy[0])
    qpos[1] = float(mid_xy[1])
    qpos[2] = max(0.70, float(qpos[2]))
    half_y = 0.5 * mid_yaw
    qpos[3:7] = np.array([math.cos(half_y), 0.0, 0.0, math.sin(half_y)], dtype=np.float64)

    p_l_tgt = np.array([p_left_target[0], p_left_target[1], swing_lift_m if swing_foot == FOOT_LEFT else 0.0], dtype=np.float64)
    p_r_tgt = np.array([p_right_target[0], p_right_target[1], swing_lift_m if swing_foot == FOOT_RIGHT else 0.0], dtype=np.float64)

    # Set hip-yaw joints to align with target foot yaw relative to pelvis
    q_m[2] = float(np.clip(math.atan2(math.sin(yaw_left_target - mid_yaw), math.cos(yaw_left_target - mid_yaw)), -1.2, 1.2))
    q_m[8] = float(np.clip(math.atan2(math.sin(yaw_right_target - mid_yaw), math.cos(yaw_right_target - mid_yaw)), -1.2, 1.2))

    # Keep waist upright & subtle counter-swing arm pose
    q_m[12:15] = 0.0
    if swing_foot == FOOT_LEFT:
        q_m[15], q_m[22] = 0.10, 0.30
    elif swing_foot == FOOT_RIGHT:
        q_m[15], q_m[22] = 0.30, 0.10

    eye3 = (damping ** 2) * np.eye(3, dtype=np.float64)
    for _ in range(n_iters):
        fk = g1_leg_fk_np(q_m, root_pos=qpos[:3], root_quat=qpos[3:7])
        p_l_cur = fk["left_sole_points"][1]
        p_r_cur = fk["right_sole_points"][1]
        err_l = p_l_tgt - p_l_cur
        err_r = p_r_tgt - p_r_cur
        if float(np.linalg.norm(err_l)) < 3e-3 and float(np.linalg.norm(err_r)) < 3e-3:
            break
        j_l, j_r = g1_leg_jacobian_np(q_m, root_quat=qpos[3:7])
        dq_l = j_l.T @ np.linalg.solve(j_l @ j_l.T + eye3, err_l)
        dq_r = j_r.T @ np.linalg.solve(j_r @ j_r.T + eye3, err_r)
        # Keep hip-yaw mostly tracking yaw target, damp ankle roll oscillation
        dq_l[2] *= 0.2
        dq_r[2] *= 0.2
        q_m[0:6] = np.clip(q_m[0:6] + 0.75 * dq_l, -2.5, 2.5)
        q_m[6:12] = np.clip(q_m[6:12] + 0.75 * dq_r, -2.5, 2.5)
        q_m[3] = float(np.clip(q_m[3], 0.08, 2.4))
        q_m[9] = float(np.clip(q_m[9], 0.08, 2.4))

    qpos[7:36] = q_m
    return qpos


# ---------------------------------------------------------------------------
# Architectural 3D Decorative Overlays (Footsteps, Path, Velocity Arrows)
# ---------------------------------------------------------------------------

_SOLE_HALF = np.array([0.078, 0.033, 0.0020], dtype=np.float64)
_TOE_HALF = np.array([0.014, 0.029, 0.0022], dtype=np.float64)


def add_studio_footprint(
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    yaw: float,
    rgba: tuple[float, float, float, float],
    *,
    z_offset: float = 0.0035,
    with_toe_bar: bool = True,
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    p = np.array([float(pos[0]), float(pos[1]), float(pos[2]) + z_offset], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, _SOLE_HALF, p, rot, np.asarray(rgba, dtype=np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1
    if with_toe_bar and scn.ngeom < scn.maxgeom:
        p_toe = np.array([p[0] + 0.066 * c, p[1] + 0.066 * s, p[2] + 0.0012], dtype=np.float64)
        toe_rgba = np.array(
            [min(1.0, rgba[0] * 1.15 + 0.12), min(1.0, rgba[1] * 1.15 + 0.12), min(1.0, rgba[2] * 1.15 + 0.12), min(1.0, rgba[3] + 0.14)],
            dtype=np.float32,
        )
        gt = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(gt, mujoco.mjtGeom.mjGEOM_BOX, _TOE_HALF, p_toe, rot, toe_rgba)
        gt.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1


def add_studio_segment(
    scn: mujoco.MjvScene,
    pa: Sequence[float] | np.ndarray,
    pb: Sequence[float] | np.ndarray,
    rgba: tuple[float, float, float, float],
    *,
    z_offset: float = 0.0025,
    half_width: float = 0.0055,
    half_height: float = 0.0015,
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    dx = float(pb[0]) - float(pa[0])
    dy = float(pb[1]) - float(pa[1])
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-4:
        return
    ang = math.atan2(dy, dx)
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    mid = np.array([0.5 * (float(pa[0]) + float(pb[0])), 0.5 * (float(pa[1]) + float(pb[1])), float(z_offset)], dtype=np.float64)
    sz = np.array([0.5 * seg_len, float(half_width), float(half_height)], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, sz, mid, rot, np.asarray(rgba, dtype=np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1


def add_studio_ray3d(
    scn: mujoco.MjvScene,
    pa: Sequence[float] | np.ndarray,
    pb: Sequence[float] | np.ndarray,
    rgba: tuple[float, float, float, float],
    *,
    width: float = 0.0020,
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    p0 = np.asarray(pa, dtype=np.float64)[:3]
    p1 = np.asarray(pb, dtype=np.float64)[:3]
    if float(np.linalg.norm(p1 - p0)) < 1e-4:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(width), p0, p1)
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1


def add_studio_disc(
    scn: mujoco.MjvScene,
    pos_xy: np.ndarray | Sequence[float],
    radius: float,
    height: float,
    rgba: tuple[float, float, float, float],
    *,
    z_base: float = 0.001,
) -> None:
    if scn.ngeom >= scn.maxgeom or radius <= 0.0 or height <= 0.0:
        return
    p = np.array([float(pos_xy[0]), float(pos_xy[1]), float(z_base) + 0.5 * float(height)], dtype=np.float64)
    sz = np.array([float(radius), 0.5 * float(height), 0.0], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, sz, p, np.eye(3, dtype=np.float64).reshape(-1), np.asarray(rgba, dtype=np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1


# ---------------------------------------------------------------------------
# Publication-Grade PIL HUD & 2x Super-Sampled Anti-Aliased BEV PiP
# ---------------------------------------------------------------------------

_FONT_BOLD = Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf")
_FONT_REG = Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf")
_FONT_MONO = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


class StudioHudRenderer:
    """Anti-aliased title pill (reference-image style), compact telemetry & 2x SSAA BEV PiP."""

    def __init__(self, *, hud_mode: str = "full", title: str = "Sparse Forest") -> None:
        self.hud_mode = hud_mode
        self.title = str(title)
        self._font_bold = _load_font(_FONT_BOLD, 22)
        self._font_reg = _load_font(_FONT_REG, 21)
        self._font_small = _load_font(_FONT_MONO, 14)
        self._font_pip = _load_font(_FONT_BOLD, 12)

    def _draw_bev_pip(
        self,
        grid_4x64x64: np.ndarray,
        *,
        local_tubes: Sequence[DynamicObstacleTube],
        p_td_odom: np.ndarray | None,
        psi_td_odom: float,
        p_left_odom: np.ndarray | None,
        p_right_odom: np.ndarray | None,
        planned_steps_odom: Sequence[FootstepTarget],
        tier_name: str,
        pip_size: int = 180,
    ) -> Image.Image:
        ss_sz = pip_size * 2
        occ_low = np.asarray(grid_4x64x64[0], dtype=np.float32)
        occ_body = np.asarray(grid_4x64x64[1], dtype=np.float32)
        vis_conf = np.asarray(grid_4x64x64[3], dtype=np.float32)
        nx, ny = occ_low.shape

        row_ix = np.clip((nx - 1) - (np.arange(ss_sz, dtype=np.int32) * nx) // ss_sz, 0, nx - 1)
        col_iy = np.clip((ny - 1) - (np.arange(ss_sz, dtype=np.int32) * ny) // ss_sz, 0, ny - 1)
        ol = occ_low[np.ix_(row_ix, col_iy)]
        ob = occ_body[np.ix_(row_ix, col_iy)]
        vc = vis_conf[np.ix_(row_ix, col_iy)]

        arr = np.empty((ss_sz, ss_sz, 4), dtype=np.uint8)
        arr[:, :, 0] = np.clip(26.0 + 36.0 * vc, 0.0, 255.0).astype(np.uint8)
        arr[:, :, 1] = np.clip(32.0 + 40.0 * vc, 0.0, 255.0).astype(np.uint8)
        arr[:, :, 2] = np.clip(42.0 + 46.0 * vc, 0.0, 255.0).astype(np.uint8)
        arr[:, :, 3] = 236

        low_m = ol > 0.15
        if bool(np.any(low_m)):
            al = np.clip(ol[low_m], 0.0, 1.0)
            arr[low_m, 0] = np.clip((1.0 - al) * arr[low_m, 0] + al * 228.0, 0.0, 255.0).astype(np.uint8)
            arr[low_m, 1] = np.clip((1.0 - al) * arr[low_m, 1] + al * 188.0, 0.0, 255.0).astype(np.uint8)
            arr[low_m, 2] = np.clip((1.0 - al) * arr[low_m, 2] + al * 105.0, 0.0, 255.0).astype(np.uint8)

        body_m = ob > 0.15
        if bool(np.any(body_m)):
            ab = np.clip(ob[body_m], 0.0, 1.0)
            arr[body_m, 0] = np.clip((1.0 - ab) * arr[body_m, 0] + ab * 225.0, 0.0, 255.0).astype(np.uint8)
            arr[body_m, 1] = np.clip((1.0 - ab) * arr[body_m, 1] + ab * 95.0, 0.0, 255.0).astype(np.uint8)
            arr[body_m, 2] = np.clip((1.0 - ab) * arr[body_m, 2] + ab * 82.0, 0.0, 255.0).astype(np.uint8)

        canvas = Image.fromarray(arr, mode="RGBA")
        draw = ImageDraw.Draw(canvas)

        x_min, x_span = -1.00, 4.48
        y_min, y_span = -2.24, 4.48
        px_per_m = float(ss_sz) / 4.48

        def _xy_to_px(lx: float, ly: float) -> tuple[float, float]:
            r_f = (1.0 - (lx - x_min) / x_span) * (ss_sz - 1)
            c_f = (1.0 - (ly - y_min) / y_span) * (ss_sz - 1)
            return c_f, r_f

        scale = max(0.5, float(pip_size) / 220.0)
        ln_w = max(2, round(2.5 * scale))
        ox, oy = _xy_to_px(0.0, 0.0)
        ch = round(11 * scale)
        draw.line([(ox - ch, oy), (ox + ch, oy)], fill=(140, 155, 175, 190), width=ln_w)
        draw.line([(ox, oy - ch), (ox, oy + ch)], fill=(140, 155, 175, 190), width=ln_w)

        for ob_t in local_tubes:
            cx, cy = _xy_to_px(float(ob_t.pos_xy[0]), float(ob_t.pos_xy[1]))
            rad = max(5.0, float(ob_t.radius) * px_per_m)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(235, 242, 250, 235), width=ln_w)
            if math.hypot(float(ob_t.vel_xy[0]), float(ob_t.vel_xy[1])) > 0.08:
                ex, ey = _xy_to_px(float(ob_t.pos_xy[0]) + 0.5 * float(ob_t.vel_xy[0]), float(ob_t.pos_xy[1]) + 0.5 * float(ob_t.vel_xy[1]))
                draw.line([(cx, cy), (ex, ey)], fill=(95, 225, 235, 240), width=max(2, round(3.5 * scale)))

        if p_td_odom is not None:
            ptd = np.asarray(p_td_odom, dtype=np.float64)
            rf_dot = max(4, round(6.5 * scale))
            for p_foot, col in ((p_left_odom, (75, 195, 255, 245)), (p_right_odom, (245, 150, 75, 245))):
                if p_foot is not None:
                    pl_loc, _ = world_to_local_pose_np(p_foot, psi_td_odom, ptd, psi_td_odom)
                    fx, fy = _xy_to_px(float(pl_loc[0]), float(pl_loc[1]))
                    draw.ellipse([fx - rf_dot, fy - rf_dot, fx + rf_dot, fy + rf_dot], fill=col)

            prev_p = (ox, oy)
            for k_i, st_k in enumerate(planned_steps_odom):
                sk_loc, _ = world_to_local_pose_np(st_k.pos, st_k.yaw, ptd, psi_td_odom)
                sx, sy = _xy_to_px(float(sk_loc[0]), float(sk_loc[1]))
                draw.line([prev_p, (sx, sy)], fill=(175, 230, 200, 195), width=ln_w)
                scol = (60, 185, 255, 250) if st_k.foot == FOOT_LEFT else (245, 138, 60, 250)
                rr = max(4, round((7.5 if k_i == 0 else 5.0) * scale))
                draw.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=scol)
                prev_p = (sx, sy)

        pip_img = canvas.resize((pip_size, pip_size), Image.Resampling.LANCZOS)
        # Apply rounded mask + crisp subtle frame
        rad_box = max(6, round(14 * scale))
        mask = Image.new("L", (pip_size, pip_size), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, pip_size - 1, pip_size - 1], radius=rad_box, fill=255)
        pip_img.putalpha(mask)
        d_pip = ImageDraw.Draw(pip_img)
        d_pip.rounded_rectangle([0, 0, pip_size - 1, pip_size - 1], radius=rad_box, outline=(215, 224, 236, 220), width=max(1, round(2 * scale)))

        # Tier status badge inside top-left of BEV PiP
        if tier_name == "hold_step":
            b_col, b_txt = (52, 196, 120, 235), "HOLD"
        elif tier_name == "ds_stop":
            b_col, b_txt = (72, 156, 245, 235), "STOP"
        else:
            b_col, b_txt = (238, 162, 56, 235), "REPLAN"
        b_font = _load_font(_FONT_BOLD, max(10, round(pip_size * 0.056)))
        bx0 = max(5, round(10 * scale))
        by0 = max(5, round(10 * scale))
        btw = d_pip.textlength(b_txt, font=b_font)
        bw = round(btw + 14 * scale)
        bh = max(14, round(22 * scale))
        d_pip.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=max(4, round(6 * scale)), fill=b_col)
        d_pip.text((bx0 + bw * 0.5, by0 + bh * 0.5), b_txt, font=b_font, fill=(255, 255, 255, 255), anchor="mm")
        return pip_img

    def composite(
        self,
        frame_rgb: np.ndarray,
        *,
        time_s: float = 0.0,
        dist_m: float = 0.0,
        step_id: int = 0,
        tier_name: str = "",
        wm_dhat: float = 0.0,
        ghost_label: str = "",
        grid_4x64x64: np.ndarray | None = None,
        local_tubes: Sequence[DynamicObstacleTube] = (),
        p_td_odom: np.ndarray | None = None,
        psi_td_odom: float = 0.0,
        p_left_odom: np.ndarray | None = None,
        p_right_odom: np.ndarray | None = None,
        planned_steps_odom: Sequence[FootstepTarget] = (),
    ) -> np.ndarray:
        if self.hud_mode == "none":
            return frame_rgb

        h, w, _ = frame_rgb.shape
        base = Image.fromarray(frame_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # 1. Top-left Navy Title Pill (G1 | <Scenario>) matching reference image
        pad_x, pad_y = 20, 18
        g1_w = draw.textlength("G1", font=self._font_bold)
        sep_w = draw.textlength("  |  ", font=self._font_reg)
        title_w = draw.textlength(self.title, font=self._font_reg)
        pill_w = round(g1_w + sep_w + title_w + 34)
        pill_h = 40
        draw.rounded_rectangle([pad_x, pad_y, pad_x + pill_w, pad_y + pill_h], radius=10, fill=(44, 71, 111, 236))
        cy_pill = pad_y + pill_h * 0.5
        draw.text((pad_x + 16, cy_pill), "G1", font=self._font_bold, fill=(255, 255, 255, 255), anchor="lm")
        draw.text((pad_x + 16 + g1_w, cy_pill), "  |  ", font=self._font_reg, fill=(195, 210, 230, 230), anchor="lm")
        draw.text((pad_x + 16 + g1_w + sep_w, cy_pill), self.title, font=self._font_reg, fill=(242, 246, 252, 255), anchor="lm")

        if self.hud_mode == "full":
            # Compact frosted telemetry strip under the title pill
            g_tag = f"  |  {ghost_label}" if ghost_label else ""
            risk_tag = f"  |  risk {wm_dhat:.2f}" if wm_dhat >= 0.05 else ""
            info_str = f"t {time_s:5.1f}s  |  s {dist_m:4.1f}m  |  step {step_id:d}{g_tag}{risk_tag}"
            iw = round(draw.textlength(info_str, font=self._font_small) + 22)
            iy0 = pad_y + pill_h + 8
            draw.rounded_rectangle([pad_x, iy0, pad_x + iw, iy0 + 26], radius=7, fill=(44, 62, 88, 185))
            draw.text((pad_x + 11, iy0 + 13), info_str, font=self._font_small, fill=(238, 244, 252, 248), anchor="lm")

        # 2. Top-right Anti-Aliased BEV PiP (preserved in both 'full' and 'minimal' modes)
        if grid_4x64x64 is not None:
            pip_sz = max(48, min(380, round(h * 0.36)))
            pip_img = self._draw_bev_pip(
                grid_4x64x64,
                local_tubes=local_tubes,
                p_td_odom=p_td_odom,
                psi_td_odom=psi_td_odom,
                p_left_odom=p_left_odom,
                p_right_odom=p_right_odom,
                planned_steps_odom=planned_steps_odom,
                tier_name=tier_name,
                pip_size=pip_sz,
            )
            px0 = w - pad_x - pip_sz
            py0 = pad_y
            rad_sh = max(6, round(14 * max(0.5, float(pip_sz) / 220.0)))
            # Soft drop shadow
            draw.rounded_rectangle([px0 + 2, py0 + 3, px0 + pip_sz + 2, py0 + pip_sz + 3], radius=rad_sh, fill=(15, 23, 42, 65))
            overlay.paste(pip_img, (px0, py0), pip_img)

        out = Image.alpha_composite(base, overlay)
        return np.asarray(out.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# High-Level Studio Scene Decoration & Recording Session
# ---------------------------------------------------------------------------


def _subsample_raycast_points(pts_w: np.ndarray | None, max_points: int = 180) -> np.ndarray:
    """Subsample raycast hits while prioritizing elevated obstacle hits over dense ground rays."""
    if pts_w is None:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.asarray(pts_w, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or max_points <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if len(arr) <= max_points:
        return arr[:, :3]
    elev_mask = arr[:, 2] > 0.035
    elev = arr[elev_mask, :3]
    ground = arr[~elev_mask, :3]
    if len(elev) == 0 or len(ground) == 0:
        stride = max(1, (len(arr) + max_points - 1) // max_points)
        return arr[::stride, :3][:max_points]
    n_elev_target = min(len(elev), max(round(0.65 * max_points), max_points - len(ground)))
    n_gnd_target = max(0, max_points - n_elev_target)
    s_e = max(1, (len(elev) + n_elev_target - 1) // max(1, n_elev_target))
    s_g = max(1, (len(ground) + n_gnd_target - 1) // max(1, n_gnd_target))
    parts = [elev[::s_e][:n_elev_target]]
    if n_gnd_target > 0:
        parts.append(ground[::s_g][:n_gnd_target])
    return np.concatenate(parts, axis=0)


def _build_bev_pad_rgb(grid_64x64: np.ndarray | None, *, tex_size: int = 256) -> np.ndarray:
    """Build crisp ``(tex_size, tex_size, 3) uint8`` texture matching MuJoCo box top-face UVs.

    MuJoCo ``mjGEOM_BOX`` top face maps row 0 -> ``+Y`` (``y_max``) and col 0 -> ``-X`` (``x_min``).
    """
    if grid_64x64 is None:
        return np.full((tex_size, tex_size, 3), (190, 210, 216), dtype=np.uint8)

    occ_low = np.asarray(grid_64x64[0], dtype=np.float32)
    occ_body = np.asarray(grid_64x64[1], dtype=np.float32)
    vis_conf = np.asarray(grid_64x64[3], dtype=np.float32)
    nx, ny = occ_low.shape

    # Map (ix, iy) -> (row = ny-1-iy, col = ix)
    vc = np.clip(vis_conf[:, ::-1].T, 0.0, 1.0)
    ol = np.clip(occ_low[:, ::-1].T, 0.0, 1.0)
    ob = np.clip(occ_body[:, ::-1].T, 0.0, 1.0)

    # Architectural matte palette baked onto the neutral studio floor tone (212,212,212) so the pad
    # renders OPAQUE underneath shadows, borders, and footsteps (no MuJoCo alpha-pass washout).
    rgb = np.empty((ny, nx, 3), dtype=np.float32)
    # Unobserved: subtle cool slate-gray slightly darker than floor; observed: calm matte blueprint teal
    rgb[:, :, 0] = 204.0 * (1.0 - vc) + 174.0 * vc
    rgb[:, :, 1] = 208.0 * (1.0 - vc) + 206.0 * vc
    rgb[:, :, 2] = 212.0 * (1.0 - vc) + 214.0 * vc

    # Low obstacle layer (refined warm amber)
    low_m = ol > 0.15
    if bool(np.any(low_m)):
        al = np.clip(0.35 + 0.65 * ol[low_m], 0.0, 1.0)
        rgb[low_m, 0] = (1.0 - al) * rgb[low_m, 0] + al * 234.0
        rgb[low_m, 1] = (1.0 - al) * rgb[low_m, 1] + al * 188.0
        rgb[low_m, 2] = (1.0 - al) * rgb[low_m, 2] + al * 92.0

    # Body obstacle layer (refined coral-red) on top
    body_m = ob > 0.15
    if bool(np.any(body_m)):
        ab = np.clip(0.40 + 0.60 * ob[body_m], 0.0, 1.0)
        rgb[body_m, 0] = (1.0 - ab) * rgb[body_m, 0] + ab * 224.0
        rgb[body_m, 1] = (1.0 - ab) * rgb[body_m, 1] + ab * 102.0
        rgb[body_m, 2] = (1.0 - ab) * rgb[body_m, 2] + ab * 92.0

    img = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    rep_y = max(1, tex_size // ny)
    rep_x = max(1, tex_size // nx)
    return np.repeat(np.repeat(img, rep_y, axis=0), rep_x, axis=1)[:tex_size, :tex_size]


class BevGroundPadController:
    """Updates the single ``bev_pad_geom`` mocap pose and dynamic 2D perception texture on ``m_vis``."""

    def __init__(self, model_vis: mujoco.MjModel) -> None:
        self.model = model_vis
        self.body_id = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_BODY, "bev_pad_body"))
        self.mocap_id = int(model_vis.body_mocapid[self.body_id]) if self.body_id >= 0 else -1
        self.tex_id = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_TEXTURE, "bev_pad_tex"))
        self.mat_id = int(mujoco.mj_name2id(model_vis, mujoco.mjtObj.mjOBJ_MATERIAL, "bev_pad_mat"))
        self.tex_size = int(model_vis.tex_width[self.tex_id]) if self.tex_id >= 0 else 0
        self.tex_adr = int(model_vis.tex_adr[self.tex_id]) if self.tex_id >= 0 else -1
        self._xc = 0.5 * (EGO_GRID_X_MIN + EGO_GRID_X_MAX)
        self._yc = 0.5 * (EGO_GRID_Y_MIN + EGO_GRID_Y_MAX)

    def set_obstacle_mocap(
        self,
        data_vis: mujoco.MjData,
        mocap_pos: np.ndarray | None,
        mocap_quat: np.ndarray | None,
    ) -> None:
        if mocap_pos is None or mocap_quat is None or self.model.nmocap <= 0:
            return
        max_obs = self.mocap_id if self.mocap_id >= 0 else int(self.model.nmocap)
        n_copy = min(len(mocap_pos), max_obs)
        if n_copy > 0:
            data_vis.mocap_pos[:n_copy] = mocap_pos[:n_copy]
            data_vis.mocap_quat[:n_copy] = mocap_quat[:n_copy]

    def update(
        self,
        data_vis: mujoco.MjData,
        renderer: mujoco.Renderer | None,
        *,
        visible: bool,
        frame_xy_yaw: tuple[float, float, float] | None,
        grid_64x64: np.ndarray | None,
    ) -> None:
        if self.mocap_id < 0 or self.mat_id < 0:
            return
        if not visible or frame_xy_yaw is None:
            data_vis.mocap_pos[self.mocap_id] = [0.0, 0.0, -5.0]
            self.model.mat_rgba[self.mat_id, 3] = 0.0
            return

        ox, oy, oyaw = float(frame_xy_yaw[0]), float(frame_xy_yaw[1]), float(frame_xy_yaw[2])
        c, s = math.cos(oyaw), math.sin(oyaw)
        half = 0.5 * oyaw
        data_vis.mocap_pos[self.mocap_id] = [ox + c * self._xc - s * self._yc, oy + s * self._xc + c * self._yc, 0.0004]
        data_vis.mocap_quat[self.mocap_id] = [math.cos(half), 0.0, 0.0, math.sin(half)]
        self.model.mat_rgba[self.mat_id, 3] = 1.0

        if self.tex_id >= 0 and self.tex_adr >= 0 and self.tex_size > 0:
            tex_rgb = _build_bev_pad_rgb(grid_64x64, tex_size=self.tex_size)
            n_bytes = tex_rgb.size
            self.model.tex_data[self.tex_adr : self.tex_adr + n_bytes] = tex_rgb.ravel()
            if renderer is not None and hasattr(renderer, "_mjr_context"):
                if hasattr(renderer, "_gl_context") and renderer._gl_context is not None:
                    renderer._gl_context.make_current()
                mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.tex_id)


def _draw_bev_window_overlay(
    scn: mujoco.MjvScene,
    frame_xy_yaw: tuple[float, float, float] | None,
    *,
    x_min: float = EGO_GRID_X_MIN,
    x_max: float = EGO_GRID_X_MAX,
    y_min: float = EGO_GRID_Y_MIN,
    y_max: float = EGO_GRID_Y_MAX,
    border_rgba: tuple[float, float, float, float] = (0.08, 0.58, 0.66, 0.78),
    front_rgba: tuple[float, float, float, float] = (0.06, 0.74, 0.78, 0.94),
    bracket_rgba: tuple[float, float, float, float] = (0.05, 0.44, 0.54, 0.92),
    grid_rgba: tuple[float, float, float, float] = (0.10, 0.60, 0.68, 0.24),
    n_div: int = 8,
) -> None:
    """Draw the exact ``4.48 x 4.48 m`` BEV window anchored at ``F_stance_td`` with macro grid, L-brackets & +X chevron."""
    if frame_xy_yaw is None:
        return
    ox, oy, oyaw = float(frame_xy_yaw[0]), float(frame_xy_yaw[1]), float(frame_xy_yaw[2])
    c, s = math.cos(oyaw), math.sin(oyaw)

    def _to_world(lx: float, ly: float) -> tuple[float, float]:
        return (ox + c * lx - s * ly, oy + s * lx + c * ly)

    # Interior 8x8 macro grid (each cell = 8x8 raw 0.07 m BEV cells = 0.56 m)
    if n_div >= 2:
        for k in range(1, int(n_div)):
            frac = k / float(n_div)
            lx = x_min + frac * (x_max - x_min)
            ly = y_min + frac * (y_max - y_min)
            add_studio_segment(
                scn,
                _to_world(lx, y_min),
                _to_world(lx, y_max),
                grid_rgba,
                z_offset=0.0016,
                half_width=0.0036,
                half_height=0.0008,
            )
            add_studio_segment(
                scn,
                _to_world(x_min, ly),
                _to_world(x_max, ly),
                grid_rgba,
                z_offset=0.0016,
                half_width=0.0036,
                half_height=0.0008,
            )

    # Outer rectangular window border (pad ends by half_width for clean mitered corners)
    hw_b = 0.0110
    hw_f = 0.0150
    add_studio_segment(
        scn,
        _to_world(x_min, y_min - hw_b),
        _to_world(x_min, y_max + hw_b),
        border_rgba,
        z_offset=0.0019,
        half_width=hw_b,
        half_height=0.0010,
    )
    add_studio_segment(
        scn,
        _to_world(x_min - hw_b, y_min),
        _to_world(x_max + hw_f, y_min),
        border_rgba,
        z_offset=0.0019,
        half_width=hw_b,
        half_height=0.0010,
    )
    add_studio_segment(
        scn,
        _to_world(x_min - hw_b, y_max),
        _to_world(x_max + hw_f, y_max),
        border_rgba,
        z_offset=0.0019,
        half_width=hw_b,
        half_height=0.0010,
    )
    # Stronger +X forward edge for heading legibility
    add_studio_segment(
        scn,
        _to_world(x_max, y_min - hw_b),
        _to_world(x_max, y_max + hw_b),
        front_rgba,
        z_offset=0.0020,
        half_width=hw_f,
        half_height=0.0010,
    )

    # Crisp L-shaped corner brackets (half_height=0.0012 distinguishes accent geoms cleanly)
    blen = 0.34
    hw_k = 0.020
    for cx, sx_dir in ((x_min, 1.0), (x_max, -1.0)):
        for cy, sy_dir in ((y_min, 1.0), (y_max, -1.0)):
            add_studio_segment(
                scn,
                _to_world(cx, cy - sy_dir * hw_k),
                _to_world(cx, cy + sy_dir * blen),
                bracket_rgba,
                z_offset=0.0022,
                half_width=hw_k,
                half_height=0.0012,
            )
            add_studio_segment(
                scn,
                _to_world(cx - sx_dir * hw_k, cy),
                _to_world(cx + sx_dir * blen, cy),
                bracket_rgba,
                z_offset=0.0022,
                half_width=hw_k,
                half_height=0.0012,
            )

    # Forward +X chevron at front-edge midpoint
    ch_tip = _to_world(x_max + 0.22, 0.0)
    ch_l = _to_world(x_max + 0.04, 0.20)
    ch_r = _to_world(x_max + 0.04, -0.20)
    add_studio_segment(scn, ch_l, ch_tip, front_rgba, z_offset=0.0022, half_width=0.016, half_height=0.0012)
    add_studio_segment(scn, ch_r, ch_tip, front_rgba, z_offset=0.0022, half_width=0.016, half_height=0.0012)

    # Subtle F_stance_td origin crosshair
    add_studio_segment(scn, _to_world(-0.14, 0.0), _to_world(0.14, 0.0), bracket_rgba, z_offset=0.0021, half_width=0.008, half_height=0.0012)
    add_studio_segment(scn, _to_world(0.0, -0.14), _to_world(0.0, 0.14), bracket_rgba, z_offset=0.0021, half_width=0.008, half_height=0.0012)


def _obstacle_surface_points(
    mid360_hits_w: np.ndarray | None,
    d435_hits_w: np.ndarray | None,
    *,
    z_min: float = 0.09,
    max_points: int = 120,
    max_range_m: float = 4.5,
    angular_buckets: int | None = None,
    origin_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    chunks = []
    for arr in (mid360_hits_w, d435_hits_w):
        if arr is not None:
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 2 and len(a) > 0:
                m = a[:, 2] > float(z_min)
                if origin_xy is not None and max_range_m > 0.0:
                    dx = a[:, 0] - float(origin_xy[0])
                    dy = a[:, 1] - float(origin_xy[1])
                    m &= (dx * dx + dy * dy) <= float(max_range_m) ** 2
                if bool(np.any(m)):
                    chunks.append(a[m, :3])
    if not chunks:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.concatenate(chunks, axis=0)
    if angular_buckets is not None and angular_buckets > 0 and origin_xy is not None:
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        dx = pts[:, 0] - ox
        dy = pts[:, 1] - oy
        ang = np.arctan2(dy, dx)
        dist2 = dx * dx + dy * dy
        bins = np.floor((ang + math.pi) / (2.0 * math.pi) * angular_buckets).astype(np.int32)
        bins = np.clip(bins, 0, angular_buckets - 1)
        picked = []
        for b in range(angular_buckets):
            idx_b = np.nonzero(bins == b)[0]
            if len(idx_b) > 0:
                # Pick nearest foreground hit along each angular ray direction
                nearest = idx_b[int(np.argmin(dist2[idx_b]))]
                picked.append(pts[nearest])
        return np.stack(picked, axis=0) if picked else np.zeros((0, 3), dtype=np.float32)
    if len(pts) <= max_points:
        return pts
    stride = max(1, (len(pts) + max_points - 1) // max_points)
    return pts[::stride][:max_points]


def decorate_studio_scene(
    scn: mujoco.MjvScene,
    *,
    se2_path_xy: np.ndarray | None,
    ego_corridor_xy: np.ndarray | None,
    exec_mode: int,
    p_st_now: np.ndarray,
    psi_st_now: float,
    cur_tier: str,
    vis_u1_p: np.ndarray,
    vis_u1_yaw: float,
    u2_p: np.ndarray | None,
    u2_yaw: float | None,
    upcoming_world: Sequence[tuple[int, np.ndarray, float]],
    terminal_ref: tuple[np.ndarray, float, np.ndarray, float] | None,
    is_random_forest: bool,
    rf_goal_xy: np.ndarray | None,
    rf_goal_yaw: float,
    obj_marker: tuple[np.ndarray, float] | None,
    legacy_obstacles: Sequence[DynamicObstacleTube],
    obs_eval_t: float,
    dynamic_scene_obs: Sequence[ss.EgoSceneObstacle],
    vis_raycast: bool,
    mid360_hits_w: np.ndarray | None,
    d435_hits_w: np.ndarray | None,
    raycast_style: str = "contours",
    sensor_origin_w: np.ndarray | None = None,
    pelvis_xy_yaw: tuple[float, float, float] | None = None,
    bev_frame_xy_yaw: tuple[float, float, float] | None = None,
    local_tubes: Sequence[DynamicObstacleTube] = (),
) -> None:
    """Populate clean minimalist architectural 3D overlays onto ``scn``."""
    if se2_path_xy is not None and len(se2_path_xy) >= 2:
        pts = np.asarray(se2_path_xy, dtype=np.float64)
        stride = max(1, (len(pts) - 1 + 31) // 32)
        idxs = list(range(0, len(pts), stride))
        if idxs[-1] != len(pts) - 1:
            idxs.append(len(pts) - 1)
        for a_i, b_i in pairwise(idxs):
            add_studio_segment(scn, pts[a_i], pts[b_i], ARCH_PATH_RGBA, z_offset=0.0022, half_width=0.008)
        add_studio_disc(scn, pts[-1], 0.052, 0.010, ARCH_GOAL_RGBA, z_base=0.001)
    elif ego_corridor_xy is not None and len(ego_corridor_xy) >= 2:
        pts = np.asarray(ego_corridor_xy, dtype=np.float64)
        for a_i in range(len(pts) - 1):
            add_studio_segment(scn, pts[a_i], pts[a_i + 1], (0.20, 0.62, 0.72, 0.28), z_offset=0.0022, half_width=0.008)

    # Dynamic obstacle floor rings + velocity arrows (matching whitish pastel orange)
    for ob in dynamic_scene_obs:
        if ob.is_dynamic:
            (cx, cy), (vx, vy) = ob.eval_xy_vel(obs_eval_t)
            add_studio_disc(scn, (cx, cy), ob.radius + 0.04, 0.005, (0.97, 0.72, 0.46, 0.28), z_base=0.001)
            if math.hypot(vx, vy) > 0.05:
                add_studio_segment(scn, (cx, cy), (cx + 0.6 * vx, cy + 0.6 * vy), (0.95, 0.60, 0.26, 0.65), z_offset=0.004, half_width=0.008)

    # Subtle live stance highlight pad
    st_col = (0.20, 0.78, 0.48, 0.38) if cur_tier == "hold_step" else ((0.94, 0.64, 0.22, 0.45) if cur_tier else (0.72, 0.78, 0.86, 0.30))
    add_studio_footprint(scn, np.array([p_st_now[0], p_st_now[1], 0.0]), psi_st_now, st_col, z_offset=0.0020, with_toe_bar=False)

    # Terminal stance & goal heading arrow
    if terminal_ref is not None:
        t_alpha = 0.48 if is_random_forest else 0.26
        add_studio_footprint(scn, terminal_ref[0], terminal_ref[1], (0.16, 0.74, 0.46, t_alpha), z_offset=0.0024, with_toe_bar=True)
        add_studio_footprint(scn, terminal_ref[2], terminal_ref[3], (0.16, 0.74, 0.46, t_alpha), z_offset=0.0024, with_toe_bar=True)
        if is_random_forest and rf_goal_xy is not None:
            add_studio_segment(
                scn,
                (float(rf_goal_xy[0]), float(rf_goal_xy[1])),
                (float(rf_goal_xy[0]) + 0.55 * math.cos(rf_goal_yaw), float(rf_goal_xy[1]) + 0.55 * math.sin(rf_goal_yaw)),
                (0.16, 0.80, 0.48, 0.75),
                z_offset=0.004,
                half_width=0.010,
            )

    if obj_marker is not None:
        add_studio_disc(scn, obj_marker[0], 0.10, 0.85, (0.52, 0.46, 0.78, 0.60), z_base=0.0)

    # Planned step chain u_1..u_K
    alpha_sched = (0.78, 0.54, 0.38, 0.26, 0.18, 0.13)
    if exec_mode in (MODE_L_SWING, MODE_R_SWING):
        u1_foot = FOOT_LEFT if exec_mode == MODE_L_SWING else FOOT_RIGHT
        chain: list[tuple[int, np.ndarray, float]] = [
            (u1_foot, np.array([vis_u1_p[0], vis_u1_p[1], 0.0], dtype=np.float64), float(vis_u1_yaw)),
        ]
        if u2_p is not None and u2_yaw is not None:
            chain.append((1 - u1_foot, np.array([u2_p[0], u2_p[1], 0.0], dtype=np.float64), float(u2_yaw)))
        for ft_k, p_k, yaw_k in upcoming_world:
            chain.append((int(ft_k), np.array([p_k[0], p_k[1], 0.0], dtype=np.float64), float(yaw_k)))

        prev_pt = np.array([p_st_now[0], p_st_now[1], 0.0], dtype=np.float64)
        for idx_k, (ft_k, pk, yk) in enumerate(chain):
            a_k = alpha_sched[min(idx_k, len(alpha_sched) - 1)]
            rgb = ARCH_LEFT_RGB if ft_k == FOOT_LEFT else ARCH_RIGHT_RGB
            add_studio_segment(scn, prev_pt, pk, (0.52, 0.72, 0.82, max(0.14, 0.50 * a_k)), z_offset=0.0028, half_width=0.005)
            add_studio_footprint(scn, pk, yk, (rgb[0], rgb[1], rgb[2], a_k), z_offset=0.0036 - 0.0002 * min(idx_k, 5), with_toe_bar=True)
            prev_pt = pk
    else:
        add_studio_footprint(scn, np.array([vis_u1_p[0], vis_u1_p[1], 0.0]), float(vis_u1_yaw), (0.16, 0.74, 0.46, 0.55), z_offset=0.0036, with_toe_bar=True)

    # Legacy decorative obstacles (non-ego scenarios)
    for ob in legacy_obstacles:
        add_studio_disc(scn, ob.center_at(obs_eval_t), ob.radius, ob.height, ARCH_OBS_DYNAMIC if ob.height > G1_LOW_OBS_HEIGHT_MAX else ARCH_OBS_LOW, z_base=0.0)

    # Clean 3D perception visualization ("contours" | "rays" | "fov" | "dots")
    if vis_raycast:
        ident = np.eye(3, dtype=np.float64).reshape(-1)
        style_rc = str(raycast_style).strip().lower()
        if style_rc in ("contours", "rays", "fov"):
            bev_anchor = (
                bev_frame_xy_yaw
                if bev_frame_xy_yaw is not None
                else (float(p_st_now[0]), float(p_st_now[1]), float(psi_st_now))
            )
            _draw_bev_window_overlay(scn, bev_anchor)

        if style_rc == "contours":
            o_xy = None if pelvis_xy_yaw is None else (float(pelvis_xy_yaw[0]), float(pelvis_xy_yaw[1]))
            pts_obs = _obstacle_surface_points(
                mid360_hits_w,
                d435_hits_w,
                z_min=0.09,
                max_points=120,
                max_range_m=4.5,
                origin_xy=o_xy,
            )
            sz = np.array([0.0050, 0.0, 0.0], dtype=np.float64)
            rgba_f = np.array([0.12, 0.72, 0.78, 0.78], dtype=np.float32)
            for idx in range(len(pts_obs)):
                if scn.ngeom >= scn.maxgeom - 16:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, sz, pts_obs[idx].astype(np.float64), ident, rgba_f)
                g.category = mujoco.mjtCatBit.mjCAT_DECOR
                scn.ngeom += 1
        elif style_rc == "rays":
            s_orig = (
                np.asarray(sensor_origin_w, dtype=np.float64)
                if sensor_origin_w is not None
                else (
                    np.array(
                        [
                            pelvis_xy_yaw[0] + 0.06 * math.cos(pelvis_xy_yaw[2]),
                            pelvis_xy_yaw[1] + 0.06 * math.sin(pelvis_xy_yaw[2]),
                            1.18,
                        ],
                        dtype=np.float64,
                    )
                    if pelvis_xy_yaw is not None
                    else None
                )
            )
            if s_orig is not None:
                pts_r = _obstacle_surface_points(
                    mid360_hits_w,
                    d435_hits_w,
                    z_min=0.10,
                    angular_buckets=28,
                    origin_xy=(float(s_orig[0]), float(s_orig[1])),
                )
                sz = np.array([0.0055, 0.0, 0.0], dtype=np.float64)
                rgba_pt = np.array([0.10, 0.74, 0.80, 0.85], dtype=np.float32)
                for pt in pts_r:
                    add_studio_ray3d(scn, s_orig, pt, (0.14, 0.76, 0.82, 0.24), width=0.0018)
                    if scn.ngeom < scn.maxgeom - 16:
                        g = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, sz, pt.astype(np.float64), ident, rgba_pt)
                        g.category = mujoco.mjtCatBit.mjCAT_DECOR
                        scn.ngeom += 1
        elif style_rc == "fov":
            c_st, s_st = math.cos(float(psi_st_now)), math.sin(float(psi_st_now))
            for ob_t in local_tubes[:12]:
                lx, ly = float(ob_t.pos_xy[0]), float(ob_t.pos_xy[1])
                wx = float(p_st_now[0]) + c_st * lx - s_st * ly
                wy = float(p_st_now[1]) + s_st * lx + c_st * ly
                add_studio_disc(scn, (wx, wy), float(ob_t.radius) + 0.06, 0.003, (0.14, 0.72, 0.78, 0.22), z_base=0.0012)
        else:
            for pts_w, rgba, rad in (
                (mid360_hits_w, (0.06, 0.72, 0.64, 0.78), 0.0095),
                (d435_hits_w, (0.84, 0.28, 0.68, 0.74), 0.0090),
            ):
                pts_sub = _subsample_raycast_points(pts_w, max_points=180)
                if len(pts_sub) == 0:
                    continue
                sz = np.array([rad, 0.0, 0.0], dtype=np.float64)
                rgba_f = np.asarray(rgba, dtype=np.float32)
                for idx in range(len(pts_sub)):
                    if scn.ngeom >= scn.maxgeom - 16:
                        break
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, sz, pts_sub[idx].astype(np.float64), ident, rgba_f)
                    g.category = mujoco.mjtCatBit.mjCAT_DECOR
                    scn.ngeom += 1


class FootstepStudioSession:
    """Manages studio rendering, World Model ghost inference, future buffering, and ``.vis.npz`` logging."""

    def __init__(
        self,
        vis_cfg: FootstepVisConfig,
        *,
        unitree_xml: Path,
        lock: bool,
        joint_names: Sequence[str],
        qadr: np.ndarray,
        live_mask: np.ndarray,
        fq: int,
        ego_obstacles: Sequence[ss.EgoSceneObstacle] | None,
        waist_roll_range: float | None,
        profile_name: str,
        dr_info: dict[str, Any],
        roughness: str,
        se2_path_xy: np.ndarray | None,
        ego_corridor_xy: np.ndarray | None,
        terminal_ref: tuple[np.ndarray, float, np.ndarray, float] | None,
        is_random_forest: bool,
        rf_goal_xy: np.ndarray | None,
        rf_goal_yaw: float,
        obj_marker: tuple[np.ndarray, float] | None,
        vis_npz_path: Path | None = None,
    ) -> None:
        self.cfg = vis_cfg
        self.lock = lock
        self.joint_names = list(joint_names)
        self.qadr = np.asarray(qadr, dtype=np.intp)
        self.live_mask = np.asarray(live_mask, dtype=bool)
        self.fq = int(fq)
        self.ego_obstacles = list(ego_obstacles or ())
        self.dynamic_obs = [ob for ob in self.ego_obstacles if ob.is_dynamic]
        self.profile_name = profile_name
        self.dr_info = dict(dr_info)
        self.roughness = str(roughness)
        self.se2_path_xy = None if se2_path_xy is None else np.asarray(se2_path_xy, dtype=np.float32)
        self.ego_corridor_xy = None if ego_corridor_xy is None else np.asarray(ego_corridor_xy, dtype=np.float32)
        self.terminal_ref = terminal_ref
        self.is_random_forest = bool(is_random_forest)
        self.rf_goal_xy = rf_goal_xy
        self.rf_goal_yaw = float(rf_goal_yaw)
        self.obj_marker = obj_marker
        self.vis_npz_path = vis_npz_path

        self.m_vis, self.m_ghost, self.key_light_id = build_studio_models(
            unitree_xml,
            width=vis_cfg.width,
            height=vis_cfg.height,
            lock=lock,
            ego_obstacles=self.ego_obstacles if self.ego_obstacles else None,
            waist_roll_range=waist_roll_range,
        )
        self.spot_light_id = int(mujoco.mj_name2id(self.m_vis, mujoco.mjtObj.mjOBJ_LIGHT, "studio_overhead_spot"))
        self.d_vis = mujoco.MjData(self.m_vis)
        self.camera = SmartFollowCamera(
            self.m_vis,
            mode=vis_cfg.camera,
            distance=4.4,
            elevation=-18.0,
        )
        self.occlusion_fader = ObstacleOcclusionFader(
            self.m_vis,
            occluded_alpha=vis_cfg.occluded_alpha,
        )
        self.bev_pad = BevGroundPadController(self.m_vis)
        self.compositor = HolographicGhostCompositor(
            self.m_vis,
            self.m_ghost,
            width=vis_cfg.width,
            height=vis_cfg.height,
        )
        self.hud = StudioHudRenderer(
            hud_mode=vis_cfg.hud,
            title=vis_cfg.title or format_profile_title(profile_name),
        )

        # Optional World Model setup for wm_horizon / wm_compare
        self.wm = None
        self.wm_xi: np.ndarray | None = None
        self._wm_compare_state: np.ndarray | None = None
        self._wm_compare_hist: np.ndarray | None = None
        self._wm_compare_aprev: np.ndarray | None = None
        self._wm_frame_idx: int = 0
        self._wm_cached_traj: np.ndarray | None = None
        self._wm_cached_dhat: np.ndarray | None = None
        self._wm_cached_age: int = 999

        if vis_cfg.ghosts in ("wm_horizon", "wm_compare") and vis_cfg.world_model_npz is not None and vis_cfg.world_model_npz.exists():
            from footstep_wm_np import NumpyWorldModel, build_wm_xi_vector

            self.wm = NumpyWorldModel.load(vis_cfg.world_model_npz)
            self.wm_xi = build_wm_xi_vector(
                friction=float(dr_info.get("model_friction", 0.8) or 0.8),
                roughness=self.roughness,
                kp_scale=float(dr_info.get("kp_scale", 1.0)),
                latency_ms=float(dr_info.get("latency_ms", 5.0)),
                extra_mass=float(dr_info.get("extra_mass", 0.0)),
            )

        # Future-pose ring buffer when ghosts == "future"
        self._future_delay_frames = max(2, round(vis_cfg.wm_steps[1] * 0.02 * vis_cfg.fps))
        self._future_ring: list[dict[str, Any]] = []

        # Lightweight trajectory sidecar lists for offline GPU rerendering
        self._traj_records: list[dict[str, Any]] = []

    def close(self, writer: Any | None = None) -> None:
        try:
            if writer is not None and self.cfg.ghosts == "future" and self._future_ring:
                while self._future_ring:
                    self._flush_future_frame(writer)
        finally:
            self.compositor.close()
        if self.cfg.save_traj and self.vis_npz_path is not None and self._traj_records:
            self._write_vis_npz(self.vis_npz_path)

    def _update_studio_lights(self, look_xy: Sequence[float]) -> None:
        update_studio_lights(self.m_vis, look_xy, key_light_id=self.key_light_id, spot_light_id=self.spot_light_id)

    def _to_ghost_qpos(self, qpos36: np.ndarray) -> np.ndarray:
        if self.m_ghost.nq == 36:
            return np.asarray(qpos36, dtype=np.float64).copy()
        out = np.zeros(self.m_ghost.nq, dtype=np.float64)
        out[:7] = qpos36[:7]
        q_m = qpos36[7:36]
        out[7:] = q_m[self.live_mask]
        return out

    def _compute_ghosts_now(self, frame_pkt: dict[str, Any]) -> tuple[list[GhostPoseSpec], float, str]:
        mode_g = self.cfg.ghosts
        qpos36_now = frame_pkt["qpos36"]
        wm_dhat = 0.0

        if mode_g == "off":
            return [], 0.0, ""

        if mode_g == "wm_horizon" and self.wm is not None and self.wm_xi is not None:
            from footstep_wm_np import PlannedStepItem, rollout_wm_footstep_horizon

            pol = self.wm.policy if self.wm.policy is not None else frame_pkt.get("fallback_policy")
            if pol is not None:
                stride_wm = max(1, int(self.cfg.wm_every))
                step_dt_frames = max(1, round(self.cfg.fps and (1.0 / (self.cfg.fps * self.wm.dt)) or 2))
                need_fresh = (
                    self._wm_cached_traj is None
                    or (self._wm_frame_idx % stride_wm == 0)
                    or (self._wm_cached_age + step_dt_frames >= len(self._wm_cached_traj) - self.cfg.wm_steps[1])
                )
                if need_fresh:
                    h_roll = int(self.cfg.wm_steps[1]) + max(0, (stride_wm - 1) * step_dt_frames)
                    up_items = [
                        PlannedStepItem(int(ft), np.asarray(p, dtype=np.float64), float(yw), float(dur), bool(stp))
                        for ft, p, yw, dur, stp in frame_pkt["upcoming_wm"]
                    ]
                    res = rollout_wm_footstep_horizon(
                        self.wm,
                        pol,
                        s0=frame_pkt["s71"],
                        hist0=frame_pkt["hist15x93"],
                        a_prev0=frame_pkt["a_prev29"],
                        xi=self.wm_xi,
                        exec_mode=frame_pkt["exec_mode"],
                        phi=frame_pkt["phi"],
                        t1_dur=frame_pkt["t1_dur"],
                        p_u1_w=frame_pkt["vis_u1_p"],
                        psi_u1_w=frame_pkt["vis_u1_yaw"],
                        p_u2_w=frame_pkt["u2_p"],
                        psi_u2_w=frame_pkt["u2_yaw"],
                        t2_dur=frame_pkt["t2_dur"],
                        stop2=frame_pkt["stop2"],
                        upcoming_steps=up_items,
                        sample_steps=self.cfg.wm_steps,
                        horizon=h_roll,
                    )
                    self._wm_cached_traj = res["traj_qpos"]
                    self._wm_cached_dhat = res["traj_dhat"]
                    self._wm_cached_age = 0
                else:
                    self._wm_cached_age += step_dt_frames

                self._wm_frame_idx += 1
                assert self._wm_cached_traj is not None and self._wm_cached_dhat is not None
                base_off = self._wm_cached_age
                k1 = min(base_off + int(self.cfg.wm_steps[0]), len(self._wm_cached_traj) - 1)
                k2 = min(base_off + int(self.cfg.wm_steps[1]), len(self._wm_cached_traj) - 1)
                q1 = self._wm_cached_traj[k1]
                q2 = self._wm_cached_traj[k2]
                d1 = float(self._wm_cached_dhat[k1])
                d2 = float(self._wm_cached_dhat[k2])
                wm_dhat = max(d1, d2)

                # Smoothly fade ghosts when stationary at DS_STOP
                disp1 = float(np.linalg.norm(q1[:2] - qpos36_now[:2]))
                disp2 = float(np.linalg.norm(q2[:2] - qpos36_now[:2]))
                fade1 = float(np.clip((disp1 - 0.04) / 0.08, 0.0, 1.0))
                fade2 = float(np.clip((disp2 - 0.06) / 0.10, 0.0, 1.0))
                ghosts: list[GhostPoseSpec] = []
                if fade1 > 0.05:
                    ghosts.append(GhostPoseSpec(self._to_ghost_qpos(q1), alpha=0.52 * fade1, risk=d1))
                if fade2 > 0.05:
                    ghosts.append(GhostPoseSpec(self._to_ghost_qpos(q2), alpha=0.30 * fade2, risk=d2))
                return ghosts, wm_dhat, f"WM +{self.cfg.wm_steps[0]*0.02:.2f}s / +{self.cfg.wm_steps[1]*0.02:.2f}s"

        if mode_g == "wm_compare" and self.wm is not None and self.wm_xi is not None:
            from footstep_wm_np import analytic_observation_np, flatten_history_term_major_np

            pol = self.wm.policy if self.wm.policy is not None else frame_pkt.get("fallback_policy")
            if pol is not None:
                if self._wm_compare_state is None or (self._wm_frame_idx % 18 == 0):
                    self._wm_compare_state = frame_pkt["s71"].copy()
                    self._wm_compare_hist = frame_pkt["hist15x93"].copy()
                    self._wm_compare_aprev = frame_pkt["a_prev29"].copy()
                else:
                    assert self._wm_compare_hist is not None and self._wm_compare_aprev is not None
                    for _ in range(2):
                        obs_f = flatten_history_term_major_np(self._wm_compare_hist)
                        act = np.asarray(pol(obs_f, frame_pkt["g_cur"]), dtype=np.float64)
                        self._wm_compare_state = self.wm.step(
                            self._wm_compare_state, act, self.wm_xi, prev_action=self._wm_compare_aprev
                        )
                        obs_c = analytic_observation_np(self._wm_compare_state, act, self.wm_xi, self.wm.default_joint_pos)
                        self._wm_compare_hist[:-1] = self._wm_compare_hist[1:]
                        self._wm_compare_hist[-1] = obs_c
                        self._wm_compare_aprev = act
                self._wm_frame_idx += 1
                d_cmp = self.wm.termination_prob(self._wm_compare_state)
                return [GhostPoseSpec(self._to_ghost_qpos(self._wm_compare_state[:36]), alpha=0.45, risk=d_cmp)], d_cmp, "WM Compare (0.72s)"

        if mode_g == "plan_ik" or (mode_g in ("wm_horizon", "wm_compare") and self.wm is None):
            # Fallback to fast kinematic IK ghosts when no world_model.npz was available
            exec_mode = frame_pkt["exec_mode"]
            if exec_mode in (MODE_L_SWING, MODE_R_SWING):
                p_st = frame_pkt["p_st_now"]
                psi_st = frame_pkt["psi_st_now"]
                u1_p = frame_pkt["vis_u1_p"]
                u1_yaw = frame_pkt["vis_u1_yaw"]
                u2_p = frame_pkt["u2_p"]
                u2_yaw = frame_pkt["u2_yaw"]
                if exec_mode == MODE_L_SWING:
                    q_ik1 = solve_dual_leg_ik_np(qpos36_now, u1_p, u1_yaw, p_st, psi_st, swing_foot=FOOT_RIGHT, swing_lift_m=0.05)
                    ghosts_ik = [GhostPoseSpec(self._to_ghost_qpos(q_ik1), alpha=0.42)]
                    if u2_p is not None and u2_yaw is not None:
                        q_ik2 = solve_dual_leg_ik_np(qpos36_now, u1_p, u1_yaw, u2_p, u2_yaw, swing_foot=FOOT_LEFT, swing_lift_m=0.04)
                        ghosts_ik.append(GhostPoseSpec(self._to_ghost_qpos(q_ik2), alpha=0.24))
                else:
                    q_ik1 = solve_dual_leg_ik_np(qpos36_now, p_st, psi_st, u1_p, u1_yaw, swing_foot=FOOT_LEFT, swing_lift_m=0.05)
                    ghosts_ik = [GhostPoseSpec(self._to_ghost_qpos(q_ik1), alpha=0.42)]
                    if u2_p is not None and u2_yaw is not None:
                        q_ik2 = solve_dual_leg_ik_np(qpos36_now, u2_p, u2_yaw, u1_p, u1_yaw, swing_foot=FOOT_RIGHT, swing_lift_m=0.04)
                        ghosts_ik.append(GhostPoseSpec(self._to_ghost_qpos(q_ik2), alpha=0.24))
                return ghosts_ik, 0.0, "Plan IK"
            return [], 0.0, "Plan IK"

        return [], 0.0, ""

    def _render_packet(self, frame_pkt: dict[str, Any], ghosts: list[GhostPoseSpec], wm_dhat: float, ghost_label: str) -> np.ndarray:
        self.d_vis.qpos[:] = frame_pkt["qpos_mj"]
        self.bev_pad.set_obstacle_mocap(self.d_vis, frame_pkt["mocap_pos"], frame_pkt["mocap_quat"])
        self.d_vis.time = frame_pkt["sim_time"]
        bev_anchor = frame_pkt.get("bev_frame_xy_yaw")
        if bev_anchor is None:
            bev_anchor = (float(frame_pkt["p_st_now"][0]), float(frame_pkt["p_st_now"][1]), float(frame_pkt["psi_st_now"]))
        show_bev = self.cfg.vis_raycast and str(self.cfg.raycast_style).strip().lower() in ("contours", "rays", "fov")
        self.bev_pad.update(
            self.d_vis,
            self.compositor.r_base,
            visible=show_bev,
            frame_xy_yaw=bev_anchor,
            grid_64x64=frame_pkt.get("grid_4x64x64"),
        )
        mujoco.mj_kinematics(self.m_vis, self.d_vis)
        mujoco.mj_camlight(self.m_vis, self.d_vis)

        pelvis_pos = frame_pkt["qpos36"][:3]
        pq = frame_pkt["qpos36"][3:7]
        pelvis_yaw = math.atan2(2.0 * (pq[0] * pq[3] + pq[1] * pq[2]), 1.0 - 2.0 * (pq[2] * pq[2] + pq[3] * pq[3]))
        cam = self.camera.update(self.d_vis, pelvis_pos, pelvis_yaw)
        self.occlusion_fader.update(self.d_vis, cam, sim_time=frame_pkt["sim_time"])
        self._update_studio_lights(self.camera.cam.lookat)

        def _dec(scn: mujoco.MjvScene) -> None:
            decorate_studio_scene(
                scn,
                se2_path_xy=self.se2_path_xy,
                ego_corridor_xy=self.ego_corridor_xy,
                exec_mode=frame_pkt["exec_mode"],
                p_st_now=frame_pkt["p_st_now"],
                psi_st_now=frame_pkt["psi_st_now"],
                cur_tier=frame_pkt["cur_tier"],
                vis_u1_p=frame_pkt["vis_u1_p"],
                vis_u1_yaw=frame_pkt["vis_u1_yaw"],
                u2_p=frame_pkt["u2_p"],
                u2_yaw=frame_pkt["u2_yaw"],
                upcoming_world=frame_pkt["upcoming_world"],
                terminal_ref=self.terminal_ref,
                is_random_forest=self.is_random_forest,
                rf_goal_xy=self.rf_goal_xy,
                rf_goal_yaw=self.rf_goal_yaw,
                obj_marker=self.obj_marker,
                legacy_obstacles=frame_pkt["legacy_obstacles"],
                obs_eval_t=frame_pkt["obs_eval_t"],
                dynamic_scene_obs=self.dynamic_obs,
                vis_raycast=self.cfg.vis_raycast,
                mid360_hits_w=frame_pkt.get("mid360_hits_w"),
                d435_hits_w=frame_pkt.get("d435_hits_w"),
                raycast_style=self.cfg.raycast_style,
                sensor_origin_w=np.array(
                    [
                        pelvis_pos[0] + 0.06 * math.cos(pelvis_yaw),
                        pelvis_pos[1] + 0.06 * math.sin(pelvis_yaw),
                        pelvis_pos[2] + 0.44,
                    ],
                    dtype=np.float64,
                ),
                pelvis_xy_yaw=(float(pelvis_pos[0]), float(pelvis_pos[1]), float(pelvis_yaw)),
                bev_frame_xy_yaw=frame_pkt.get("bev_frame_xy_yaw"),
                local_tubes=frame_pkt.get("local_tubes") or (),
            )

        rgb = self.compositor.render_frame(self.d_vis, cam, ghosts, decorate_scene_fn=_dec)
        rgb = self.hud.composite(
            rgb,
            time_s=frame_pkt["sim_time"],
            dist_m=frame_pkt["dist_m"],
            step_id=frame_pkt["step_id"],
            tier_name=frame_pkt["cur_tier"],
            wm_dhat=wm_dhat,
            ghost_label=ghost_label,
            grid_4x64x64=frame_pkt.get("grid_4x64x64"),
            local_tubes=frame_pkt.get("local_tubes") or (),
            p_td_odom=frame_pkt.get("p_td_odom"),
            psi_td_odom=float(frame_pkt.get("psi_td_odom", 0.0)),
            p_left_odom=frame_pkt.get("p_left_odom"),
            p_right_odom=frame_pkt.get("p_right_odom"),
            planned_steps_odom=frame_pkt.get("planned_steps_odom") or (),
        )
        return rgb

    def _flush_future_frame(self, writer: Any) -> None:
        pkt = self._future_ring.pop(0)
        n_rem = len(self._future_ring)
        ghosts: list[GhostPoseSpec] = []
        i1 = min(max(0, round(0.5 * self._future_delay_frames) - 1), n_rem - 1) if n_rem > 0 else -1
        i2 = n_rem - 1
        if i1 >= 0:
            q1 = self._future_ring[i1]["qpos36"]
            if float(np.linalg.norm(q1[:2] - pkt["qpos36"][:2])) > 0.05:
                ghosts.append(GhostPoseSpec(self._to_ghost_qpos(q1), alpha=0.42))
        if i2 > i1 >= 0:
            q2 = self._future_ring[i2]["qpos36"]
            if float(np.linalg.norm(q2[:2] - pkt["qpos36"][:2])) > 0.07:
                ghosts.append(GhostPoseSpec(self._to_ghost_qpos(q2), alpha=0.24))
        rgb = self._render_packet(pkt, ghosts, 0.0, "Future +0.36s / +0.72s")
        writer.append_data(rgb)

    def step_and_write(self, writer: Any, frame_pkt: dict[str, Any]) -> None:
        if self.cfg.save_traj and self.vis_npz_path is not None:
            self._record_traj_packet(frame_pkt)

        if self.cfg.ghosts == "future":
            self._future_ring.append(frame_pkt)
            if len(self._future_ring) > self._future_delay_frames:
                self._flush_future_frame(writer)
            return

        ghosts, wm_dhat, g_lbl = self._compute_ghosts_now(frame_pkt)
        rgb = self._render_packet(frame_pkt, ghosts, wm_dhat, g_lbl)
        writer.append_data(rgb)

    def _record_traj_packet(self, pkt: dict[str, Any]) -> None:
        self._traj_records.append(
            {
                "sim_time": float(pkt["sim_time"]),
                "s71": np.asarray(pkt["s71"], dtype=np.float32),
                "hist15x93": np.asarray(pkt["hist15x93"], dtype=np.float32),
                "a_prev29": np.asarray(pkt["a_prev29"], dtype=np.float32),
                "g_cur": np.asarray(pkt["g_cur"], dtype=np.float32),
                "exec_mode": int(pkt["exec_mode"]),
                "phi": float(pkt["phi"]),
                "t1_dur": float(pkt["t1_dur"]),
                "p_st_now": np.asarray(pkt["p_st_now"], dtype=np.float32),
                "psi_st_now": float(pkt["psi_st_now"]),
                "vis_u1_p": np.asarray(pkt["vis_u1_p"], dtype=np.float32),
                "vis_u1_yaw": float(pkt["vis_u1_yaw"]),
                "u2_p": np.asarray(pkt["u2_p"], dtype=np.float32) if pkt["u2_p"] is not None else np.zeros(3, dtype=np.float32),
                "u2_yaw": float(pkt["u2_yaw"]) if pkt["u2_yaw"] is not None else 0.0,
                "has_u2": bool(pkt["u2_p"] is not None),
                "t2_dur": float(pkt["t2_dur"]),
                "stop2": float(pkt["stop2"]),
                "upcoming_wm": list(pkt["upcoming_wm"]),
                "cur_tier": str(pkt["cur_tier"]),
                "dist_m": float(pkt["dist_m"]),
                "step_id": int(pkt["step_id"]),
                "mocap_pos": None if pkt["mocap_pos"] is None else np.asarray(pkt["mocap_pos"], dtype=np.float32),
                "mocap_quat": None if pkt["mocap_quat"] is None else np.asarray(pkt["mocap_quat"], dtype=np.float32),
                "obs_eval_t": float(pkt["obs_eval_t"]),
                "grid": None if pkt.get("grid_4x64x64") is None else np.asarray(pkt["grid_4x64x64"], dtype=np.float16),
                "p_td_odom": None if pkt.get("p_td_odom") is None else np.asarray(pkt["p_td_odom"], dtype=np.float32),
                "psi_td_odom": float(pkt.get("psi_td_odom", 0.0)),
                "p_left_odom": None if pkt.get("p_left_odom") is None else np.asarray(pkt["p_left_odom"], dtype=np.float32),
                "p_right_odom": None if pkt.get("p_right_odom") is None else np.asarray(pkt["p_right_odom"], dtype=np.float32),
                "bev_frame_xy_yaw": None if pkt.get("bev_frame_xy_yaw") is None else np.asarray(pkt["bev_frame_xy_yaw"], dtype=np.float32),
                "planned_steps_odom": list(pkt.get("planned_steps_odom") or ()),
                "local_tubes": list(pkt.get("local_tubes") or ()),
                "mid360_hits": None if pkt.get("mid360_hits_w") is None else _subsample_raycast_points(pkt["mid360_hits_w"], max_points=180).astype(np.float16),
                "d435_hits": None if pkt.get("d435_hits_w") is None else _subsample_raycast_points(pkt["d435_hits_w"], max_points=180).astype(np.float16),
            }
        )

    def _write_vis_npz(self, path: Path) -> None:
        import json

        recs = self._traj_records
        n_f = len(recs)
        max_up = max((len(r["upcoming_wm"]) for r in recs), default=0)
        up_arr = np.zeros((n_f, max(1, max_up), 6), dtype=np.float32)  # [foot, x, y, z, yaw, is_stop]
        up_dur = np.full((n_f, max(1, max_up)), 0.42, dtype=np.float32)
        up_len = np.zeros((n_f,), dtype=np.int32)
        for i, r in enumerate(recs):
            u_list = r["upcoming_wm"]
            up_len[i] = len(u_list)
            for j, (ft, pos, yaw, dur, stp) in enumerate(u_list):
                up_arr[i, j] = [float(ft), float(pos[0]), float(pos[1]), float(pos[2]), float(yaw), 1.0 if stp else 0.0]
                up_dur[i, j] = float(dur)

        # Also save planned_steps_odom for BEV PiP offline rerendering
        max_ps = max((len(r["planned_steps_odom"]) for r in recs), default=0)
        ps_arr = np.zeros((n_f, max(1, max_ps), 5), dtype=np.float32)
        ps_len = np.zeros((n_f,), dtype=np.int32)
        for i, r in enumerate(recs):
            ps_l = r["planned_steps_odom"]
            ps_len[i] = len(ps_l)
            for j, st_o in enumerate(ps_l):
                ps_arr[i, j] = [float(st_o.foot), float(st_o.pos[0]), float(st_o.pos[1]), float(st_o.pos[2]), float(st_o.yaw)]

        # Save dynamic/static local tubes for BEV PiP
        max_tb = max((len(r["local_tubes"]) for r in recs), default=0)
        tb_arr = np.zeros((n_f, max(1, max_tb), 5), dtype=np.float32)
        tb_len = np.zeros((n_f,), dtype=np.int32)
        for i, r in enumerate(recs):
            tbl = r["local_tubes"]
            tb_len[i] = len(tbl)
            for j, ob_t in enumerate(tbl):
                tb_arr[i, j] = [float(ob_t.pos_xy[0]), float(ob_t.pos_xy[1]), float(ob_t.vel_xy[0]), float(ob_t.vel_xy[1]), float(ob_t.radius)]

        meta = {
            "profile_name": self.profile_name,
            "title": self.hud.title,
            "lock": self.lock,
            "roughness": self.roughness,
            "fps": int(self.cfg.fps),
            "is_random_forest": self.is_random_forest,
            "rf_goal_xy": None if self.rf_goal_xy is None else [float(self.rf_goal_xy[0]), float(self.rf_goal_xy[1])],
            "rf_goal_yaw": self.rf_goal_yaw,
            "obj_marker": None if self.obj_marker is None else [float(self.obj_marker[0][0]), float(self.obj_marker[0][1]), float(self.obj_marker[1])],
            "terminal_ref": None if self.terminal_ref is None else [
                self.terminal_ref[0].tolist(), float(self.terminal_ref[1]), self.terminal_ref[2].tolist(), float(self.terminal_ref[3])
            ],
            "dr": {
                "model_friction": float(self.dr_info.get("model_friction", 0.8) or 0.8),
                "kp_scale": float(self.dr_info.get("kp_scale", 1.0)),
                "latency_ms": float(self.dr_info.get("latency_ms", 5.0)),
                "extra_mass": float(self.dr_info.get("extra_mass", 0.0)),
            },
            "ego_obstacles": [ob.to_cache_dict() for ob in self.ego_obstacles],
        }
        save_kw: dict[str, Any] = {
            "meta_json": np.array([json.dumps(meta)]),
            "sim_time": np.asarray([r["sim_time"] for r in recs], dtype=np.float32),
            "s71": np.stack([r["s71"] for r in recs], axis=0),
            "hist15x93": np.stack([r["hist15x93"] for r in recs], axis=0),
            "a_prev29": np.stack([r["a_prev29"] for r in recs], axis=0),
            "g_cur": np.stack([r["g_cur"] for r in recs], axis=0),
            "exec_mode": np.asarray([r["exec_mode"] for r in recs], dtype=np.int32),
            "phi": np.asarray([r["phi"] for r in recs], dtype=np.float32),
            "t1_dur": np.asarray([r["t1_dur"] for r in recs], dtype=np.float32),
            "p_st_now": np.stack([r["p_st_now"] for r in recs], axis=0),
            "psi_st_now": np.asarray([r["psi_st_now"] for r in recs], dtype=np.float32),
            "vis_u1_p": np.stack([r["vis_u1_p"] for r in recs], axis=0),
            "vis_u1_yaw": np.asarray([r["vis_u1_yaw"] for r in recs], dtype=np.float32),
            "u2_p": np.stack([r["u2_p"] for r in recs], axis=0),
            "u2_yaw": np.asarray([r["u2_yaw"] for r in recs], dtype=np.float32),
            "has_u2": np.asarray([r["has_u2"] for r in recs], dtype=bool),
            "t2_dur": np.asarray([r["t2_dur"] for r in recs], dtype=np.float32),
            "stop2": np.asarray([r["stop2"] for r in recs], dtype=np.float32),
            "upcoming_arr": up_arr,
            "upcoming_dur": up_dur,
            "upcoming_len": up_len,
            "cur_tier": np.asarray([r["cur_tier"] for r in recs]),
            "dist_m": np.asarray([r["dist_m"] for r in recs], dtype=np.float32),
            "step_id": np.asarray([r["step_id"] for r in recs], dtype=np.int32),
            "obs_eval_t": np.asarray([r["obs_eval_t"] for r in recs], dtype=np.float32),
            "joint_names": np.asarray(self.joint_names),
            "qadr": self.qadr,
            "live_mask": self.live_mask,
            "fq": np.array([self.fq], dtype=np.int32),
            "ps_arr": ps_arr,
            "ps_len": ps_len,
            "tb_arr": tb_arr,
            "tb_len": tb_len,
        }
        if self.se2_path_xy is not None:
            save_kw["se2_path_xy"] = self.se2_path_xy
        if self.ego_corridor_xy is not None:
            save_kw["ego_corridor_xy"] = self.ego_corridor_xy
        if all(r["bev_frame_xy_yaw"] is not None for r in recs):
            save_kw["bev_frame_xy_yaw"] = np.stack([r["bev_frame_xy_yaw"] for r in recs], axis=0)
        if recs[0]["mocap_pos"] is not None:
            save_kw["mocap_pos"] = np.stack([r["mocap_pos"] for r in recs], axis=0)
            save_kw["mocap_quat"] = np.stack([r["mocap_quat"] for r in recs], axis=0)
        if recs[0]["grid"] is not None and all(r["grid"] is not None for r in recs):
            save_kw["grid"] = np.stack([r["grid"] for r in recs], axis=0)
            save_kw["p_td_odom"] = np.stack([r["p_td_odom"] if r["p_td_odom"] is not None else np.zeros(3, dtype=np.float32) for r in recs], axis=0)
            save_kw["psi_td_odom"] = np.asarray([r["psi_td_odom"] for r in recs], dtype=np.float32)
            save_kw["p_left_odom"] = np.stack([r["p_left_odom"] if r["p_left_odom"] is not None else np.zeros(3, dtype=np.float32) for r in recs], axis=0)
            save_kw["p_right_odom"] = np.stack([r["p_right_odom"] if r["p_right_odom"] is not None else np.zeros(3, dtype=np.float32) for r in recs], axis=0)

        for key_h in ("mid360_hits", "d435_hits"):
            max_h = max((0 if r[key_h] is None else len(r[key_h]) for r in recs), default=0)
            if max_h > 0:
                h_arr = np.zeros((n_f, max_h, 3), dtype=np.float16)
                h_len = np.zeros((n_f,), dtype=np.int32)
                for i, r in enumerate(recs):
                    pts_i = r[key_h]
                    if pts_i is not None and len(pts_i) > 0:
                        k_i = len(pts_i)
                        h_arr[i, :k_i] = pts_i
                        h_len[i] = k_i
                save_kw[key_h] = h_arr
                save_kw[f"{key_h}_len"] = h_len

        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **save_kw)


__all__ = [
    "BevGroundPadController",
    "FootstepStudioSession",
    "FootstepVisConfig",
    "GhostPoseSpec",
    "HolographicGhostCompositor",
    "ObstacleOcclusionFader",
    "SmartFollowCamera",
    "StudioHudRenderer",
    "build_studio_models",
    "camera_world_pos",
    "decorate_studio_scene",
    "format_profile_title",
    "qpos36_to_model_qpos",
    "update_studio_lights",
]
