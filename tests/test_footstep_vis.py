"""Unit tests for studio BEV window overlay, fixed-angle camera, and obstacle occlusion fader."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts" / "deploy") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "deploy"))

import footstep_vis as fv

from supermimic.deploy.stance_estimator import MODE_L_SWING
from supermimic.planner.ego_grid import (
    EGO_GRID_X_MAX,
    EGO_GRID_X_MIN,
    EGO_GRID_Y_MAX,
    EGO_GRID_Y_MIN,
)


def _build_dummy_robot_scene(obstacles: list[dict]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[10.0, 10.0, 0.1],
        group=4,
    )
    pelvis = spec.worldbody.add_body(name="pelvis", pos=[0.0, 0.0, 0.75])
    torso = pelvis.add_body(name="torso_link", pos=[0.0, 0.0, 0.10])
    torso.add_body(name="left_shoulder_pitch_link", pos=[0.0, 0.18, 0.22])
    torso.add_body(name="right_shoulder_pitch_link", pos=[0.0, -0.18, 0.22])
    l_knee = pelvis.add_body(name="left_knee_link", pos=[0.0, 0.10, -0.35])
    r_knee = pelvis.add_body(name="right_knee_link", pos=[0.0, -0.10, -0.35])
    l_knee.add_body(name="left_ankle_roll_link", pos=[0.0, 0.0, -0.36])
    r_knee.add_body(name="right_ankle_roll_link", pos=[0.0, 0.0, -0.36])

    for idx, ob in enumerate(obstacles):
        gtype = ob["type"]
        kw = {
            "name": f"ego_obs_{idx:02d}_{ob.get('name', 'ob')}",
            "type": gtype,
            "size": ob["size"],
            "pos": ob["pos"],
            "group": 4,
            "rgba": [0.98, 0.98, 0.98, 1.0],
        }
        if "quat" in ob:
            kw["quat"] = ob["quat"]
        spec.worldbody.add_geom(**kw)

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_camera_world_pos_matches_mujoco_scene_midpoint() -> None:
    model, data = _build_dummy_robot_scene([])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [1.2, -0.7, 0.72]
    cam.azimuth = 53.0
    cam.elevation = -17.0
    cam.distance = 3.85

    scn = mujoco.MjvScene(model, maxgeom=100)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    scn_mid = 0.5 * (np.asarray(scn.camera[0].pos, dtype=np.float64) + np.asarray(scn.camera[1].pos, dtype=np.float64))
    assert np.allclose(fv.camera_world_pos(cam), scn_mid, atol=1e-5)


@pytest.mark.parametrize("mode", ["follow_3q", "fixed"])
def test_smart_follow_camera_never_changes_elevation_or_distance_when_occluded(mode: str) -> None:
    # Place a wide opaque wall directly between the camera and the robot at (0, 0)
    model, data = _build_dummy_robot_scene(
        [
            {
                "name": "wall_blocker",
                "type": mujoco.mjtGeom.mjGEOM_BOX,
                "size": [1.5, 0.25, 1.5],
                "pos": [-0.5, -1.5, 1.5],
            }
        ]
    )
    ctl = fv.SmartFollowCamera(model, mode=mode)
    pelvis = np.array([0.0, 0.0, 0.75], dtype=np.float64)
    for _ in range(30):
        cam = ctl.update(data, pelvis, 0.0)
        assert cam.elevation == pytest.approx(-18.0)
        assert cam.distance == pytest.approx(4.4)


def test_bev_window_overlay_replaces_fan_and_anchors_to_stance_td() -> None:
    model, _ = _build_dummy_robot_scene([])
    scn = mujoco.MjvScene(model, maxgeom=256)

    bev_anchor = (1.25, -0.80, math.radians(35.0))
    # Intentionally give a very different pelvis pose to verify BEV window ignores pelvis_xy_yaw
    pelvis_far = (9.0, -5.0, math.radians(-120.0))
    fv.decorate_studio_scene(
        scn,
        se2_path_xy=None,
        ego_corridor_xy=None,
        exec_mode=MODE_L_SWING,
        p_st_now=np.array([5.0, 5.0, 0.0]),
        psi_st_now=0.0,
        cur_tier="",
        vis_u1_p=np.array([5.2, 5.1, 0.0]),
        vis_u1_yaw=0.0,
        u2_p=None,
        u2_yaw=None,
        upcoming_world=(),
        terminal_ref=None,
        is_random_forest=False,
        rf_goal_xy=None,
        rf_goal_yaw=0.0,
        obj_marker=None,
        legacy_obstacles=(),
        obs_eval_t=0.0,
        dynamic_scene_obs=(),
        vis_raycast=True,
        mid360_hits_w=None,
        d435_hits_w=None,
        raycast_style="contours",
        pelvis_xy_yaw=pelvis_far,
        bev_frame_xy_yaw=bev_anchor,
    )

    # Filter BEV window segments by their thin half-height (0.0008 grid lines, 0.0010 borders, 0.0012 accents)
    grid_geoms = []
    border_geoms = []
    accent_geoms = []
    for i in range(int(scn.ngeom)):
        g = scn.geoms[i]
        hz = float(g.size[2])
        if abs(hz - 0.0008) < 1e-5:
            grid_geoms.append(np.asarray(g.pos, dtype=np.float64))
        elif abs(hz - 0.0010) < 1e-5:
            border_geoms.append((np.asarray(g.pos, dtype=np.float64), float(g.size[0]), float(g.rgba[3])))
        elif abs(hz - 0.0012) < 1e-5:
            accent_geoms.append(np.asarray(g.pos, dtype=np.float64))

    assert len(grid_geoms) == 14  # 7 interior lines along X + 7 along Y (8x8 macro cells)
    assert len(border_geoms) == 4  # 4 outer edges of the exact 4.48 x 4.48 m BEV rectangle
    assert len(accent_geoms) == 12  # 8 L-corner brackets + 2 +X chevron + 2 origin crosshair arms

    ox, oy, oyaw = bev_anchor
    c, s = math.cos(oyaw), math.sin(oyaw)

    def _world_to_local(p: np.ndarray) -> tuple[float, float]:
        dx, dy = float(p[0]) - ox, float(p[1]) - oy
        return (c * dx + s * dy, -s * dx + c * dy)

    edge_centers_local = sorted([(_world_to_local(p), hl, al) for p, hl, al in border_geoms], key=lambda item: item[0][0])
    # Back edge at x = EGO_GRID_X_MIN (-1.00), center y = 0
    assert edge_centers_local[0][0][0] == pytest.approx(EGO_GRID_X_MIN, abs=1e-4)
    assert edge_centers_local[0][0][1] == pytest.approx(0.0, abs=1e-4)
    # Front edge at x = EGO_GRID_X_MAX (+3.48), highlighted stronger than back/side edges
    assert edge_centers_local[-1][0][0] == pytest.approx(EGO_GRID_X_MAX, abs=1e-4)
    assert edge_centers_local[-1][0][1] == pytest.approx(0.0, abs=1e-4)
    assert edge_centers_local[-1][2] > edge_centers_local[0][2]
    # Left/right edges at y = +/-2.24, center x shifted by 0.5*(hw_f - hw_b) for mitered corners
    side_ys = sorted([edge_centers_local[1][0][1], edge_centers_local[2][0][1]])
    assert side_ys[0] == pytest.approx(EGO_GRID_Y_MIN, abs=1e-4)
    assert side_ys[1] == pytest.approx(EGO_GRID_Y_MAX, abs=1e-4)
    expected_side_cx = 0.5 * ((EGO_GRID_X_MIN - 0.0110) + (EGO_GRID_X_MAX + 0.0150))
    assert edge_centers_local[1][0][0] == pytest.approx(expected_side_cx, abs=1e-4)


def test_bev_window_falls_back_to_stance_pose_when_bev_frame_omitted() -> None:
    model, _ = _build_dummy_robot_scene([])
    scn = mujoco.MjvScene(model, maxgeom=128)
    fv.decorate_studio_scene(
        scn,
        se2_path_xy=None,
        ego_corridor_xy=None,
        exec_mode=MODE_L_SWING,
        p_st_now=np.array([2.0, -1.0, 0.0]),
        psi_st_now=0.0,
        cur_tier="",
        vis_u1_p=np.array([2.2, -0.9, 0.0]),
        vis_u1_yaw=0.0,
        u2_p=None,
        u2_yaw=None,
        upcoming_world=(),
        terminal_ref=None,
        is_random_forest=False,
        rf_goal_xy=None,
        rf_goal_yaw=0.0,
        obj_marker=None,
        legacy_obstacles=(),
        obs_eval_t=0.0,
        dynamic_scene_obs=(),
        vis_raycast=True,
        mid360_hits_w=None,
        d435_hits_w=None,
        raycast_style="fov",
        pelvis_xy_yaw=(10.0, 10.0, 1.5),
    )
    front_edges = [
        np.asarray(scn.geoms[i].pos, dtype=np.float64)
        for i in range(int(scn.ngeom))
        if abs(float(scn.geoms[i].size[2]) - 0.0010) < 1e-5
    ]
    assert len(front_edges) == 4
    xs = sorted(float(p[0]) for p in front_edges)
    assert xs[0] == pytest.approx(2.0 + EGO_GRID_X_MIN, abs=1e-4)
    assert xs[-1] == pytest.approx(2.0 + EGO_GRID_X_MAX, abs=1e-4)


def test_occlusion_fader_multiray_inline_obstacles_and_smooth_fade() -> None:
    # Camera looks along +Y from (0, -3.85, 0.72) toward (0, 0, 0.72)
    yaw45 = math.radians(45.0)
    obstacles = [
        # Two inline cylinders between camera and robot (both must fade)
        {"name": "inline_near", "type": mujoco.mjtGeom.mjGEOM_CYLINDER, "size": [0.14, 0.9, 0.0], "pos": [0.0, -2.5, 0.9]},
        {"name": "inline_far", "type": mujoco.mjtGeom.mjGEOM_CYLINDER, "size": [0.14, 0.9, 0.0], "pos": [0.0, -1.2, 0.9]},
        # Behind robot (must remain opaque)
        {"name": "behind", "type": mujoco.mjtGeom.mjGEOM_CYLINDER, "size": [0.20, 0.9, 0.0], "pos": [0.0, 1.5, 0.9]},
        # Off to the side (must remain opaque)
        {"name": "side", "type": mujoco.mjtGeom.mjGEOM_CYLINDER, "size": [0.15, 0.9, 0.0], "pos": [2.0, -1.5, 0.9]},
        # Low rotated box blocking ankle ray only (below pelvis z=0.75)
        {
            "name": "low_box",
            "type": mujoco.mjtGeom.mjGEOM_BOX,
            "size": [0.35, 0.12, 0.18],
            "pos": [0.10, -0.8, 0.18],
            "quat": [math.cos(0.5 * yaw45), 0.0, 0.0, math.sin(0.5 * yaw45)],
        },
    ]
    model, data = _build_dummy_robot_scene(obstacles)
    fader = fv.ObstacleOcclusionFader(model)
    assert fader.occluded_alpha == pytest.approx(0.10)

    id_by_name = {
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""): i
        for i in range(int(model.ngeom))
    }
    gid_near = id_by_name["ego_obs_00_inline_near"]
    gid_far = id_by_name["ego_obs_01_inline_far"]
    gid_behind = id_by_name["ego_obs_02_behind"]
    gid_side = id_by_name["ego_obs_03_side"]
    gid_low = id_by_name["ego_obs_04_low_box"]

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.72]
    cam.azimuth = 90.0
    cam.elevation = 0.0
    cam.distance = 3.85

    # Frame 0 snaps immediately to target alpha
    hit_ids = fader.update(data, cam, sim_time=0.0)
    assert hit_ids == {gid_near, gid_far, gid_low}
    assert model.geom_rgba[gid_near, 3] == pytest.approx(0.10)
    assert model.geom_rgba[gid_far, 3] == pytest.approx(0.10)
    assert model.geom_rgba[gid_low, 3] == pytest.approx(0.10)
    assert model.geom_rgba[gid_behind, 3] == pytest.approx(1.0)
    assert model.geom_rgba[gid_side, 3] == pytest.approx(1.0)

    # Rotate camera 180 deg to view from +Y -> only 'behind' now occludes; others smoothly fade back to 1.0
    cam.azimuth = -90.0
    hit_ids_2 = fader.update(data, cam, sim_time=0.04)
    assert hit_ids_2 == {gid_behind}
    assert 0.10 < float(model.geom_rgba[gid_near, 3]) < 1.0
    assert 0.10 < float(model.geom_rgba[gid_behind, 3]) < 1.0

    # After 1.0 s, alphas settle cleanly to exact endpoints (0.10 and 1.0)
    for k in range(25):
        fader.update(data, cam, sim_time=0.04 * (k + 2))
    assert model.geom_rgba[gid_near, 3] == pytest.approx(1.0)
    assert model.geom_rgba[gid_far, 3] == pytest.approx(1.0)
    assert model.geom_rgba[gid_low, 3] == pytest.approx(1.0)
    assert model.geom_rgba[gid_behind, 3] == pytest.approx(0.10, abs=1e-3)

    # reset() restores all base alphas
    fader.reset()
    for gid in (gid_near, gid_far, gid_behind, gid_side, gid_low):
        assert model.geom_rgba[gid, 3] == pytest.approx(1.0)


def test_occlusion_fader_handles_camera_inside_cylinder() -> None:
    model, data = _build_dummy_robot_scene(
        [{"name": "enclosing", "type": mujoco.mjtGeom.mjGEOM_CYLINDER, "size": [0.5, 1.5, 0.0], "pos": [0.0, -3.85, 1.0]}]
    )
    fader = fv.ObstacleOcclusionFader(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.72]
    cam.azimuth = 90.0
    cam.elevation = 0.0
    cam.distance = 3.85
    hit_ids = fader.update(data, cam, sim_time=0.0)
    assert len(hit_ids) == 1
    assert model.geom_rgba[next(iter(hit_ids)), 3] == pytest.approx(0.10)


def test_bev_pad_rgb_uv_orientation_and_layers() -> None:
    grid = np.zeros((6, 64, 64), dtype=np.float32)
    # Mark (+X max, +Y max) -> expected row 0, col 63 (top-right in tex) as body obstacle (coral red)
    grid[1, 63, 63] = 1.0
    grid[3, 63, 63] = 1.0
    # Mark (-X min, -Y min) -> expected row 63, col 0 (bot-left in tex) as low obstacle (amber)
    grid[0, 0, 0] = 1.0
    grid[3, 0, 0] = 1.0
    # Mark observed free cell at (ix=10, iy=20) -> row 43, col 10
    grid[3, 10, 20] = 1.0

    tex = fv._build_bev_pad_rgb(grid, tex_size=256)
    assert tex.shape == (256, 256, 3)
    assert tex.dtype == np.uint8
    # body obstacle (red dominant) at top-right texel
    assert int(tex[0, 255, 0]) > 200 and int(tex[0, 255, 1]) < 130
    # low obstacle (amber: R high, G high, B low) at bot-left texel
    assert int(tex[255, 0, 0]) > 200 and int(tex[255, 0, 1]) > 160 and int(tex[255, 0, 2]) < 120
    # observed free cell (calm matte blueprint teal) vs unobserved cool gray
    obs_px = tex[(63 - 20) * 4, 10 * 4].astype(int)
    unobs_px = tex[0, 0].astype(int)
    assert obs_px[0] < unobs_px[0] - 20 and obs_px[2] >= unobs_px[2]
