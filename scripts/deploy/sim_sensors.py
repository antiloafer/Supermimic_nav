"""Dual Head-Sensor Raycast Simulator, MjSpec Multi-Obstacle Injector & BEV PiP Renderer.

Strictly zero PyTorch / mjlab imports (depends only on stdlib, NumPy, MuJoCo, and
``supermimic.planner``) for CPU 1 kHz ``sim2sim.py`` evaluation per
``docs/EGO_VISION_FOOTSTEP_PLANNER_V2_DESIGN.md`` §§3.2, 3.5, 4.3.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from supermimic.kinematics.ego_sensor_geometry import (
    EGO_RAYCAST_GEOM_GROUP,
    G1HeadSensorMountCfg,
    SensorDegradationCfg,
    d435_unit_rays,
    mid360_unit_rays,
    rpy_extrinsic_xyz_to_mat,
)
from supermimic.planner.ego_grid import LocalEgoGridBuilder
from supermimic.planner.types import (
    FOOT_LEFT,
    G1_LOW_OBS_HEIGHT_MAX,
    DynamicObstacleTube,
    FootstepTarget,
    world_to_local_pose_np,
)

G1_UNITREE_TORSO_Z_FROM_PELVIS_M: float = 0.054
EGO_SENSOR_MODES: tuple[str, ...] = ("none", "d435", "mid360", "both")


def yaw_to_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def compute_torso_xml_z_compensation(
    model: mujoco.MjModel,
    torso_body_name: str = "torso_link",
    pelvis_body_name: str = "pelvis",
) -> float:
    """Automatic ``1.0 cm`` Z-offset compensation between ``g1_29dof.xml`` (+0.054 m) and ``mjlab/g1.xml`` (+0.044 m)."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, torso_body_name)
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pelvis_body_name)
    if torso_id < 0 or pelvis_id < 0:
        return 0.0

    dz = 0.0
    cur = int(torso_id)
    guard = 0
    while cur > 0 and cur != pelvis_id and guard < 16:
        dz += float(model.body_pos[cur, 2])
        cur = int(model.body_parentid[cur])
        guard += 1
    if cur != pelvis_id:
        return 0.0
    return float(G1_UNITREE_TORSO_Z_FROM_PELVIS_M - dz)


# ---------------------------------------------------------------------------
# Single Source of Truth: Unitree G1 Head Dual-Sensor Mount Specification (§3.2)
# ---------------------------------------------------------------------------


@dataclass
class RaycastScanPacket:
    """Single sensor scan packet ready for ``LocalEgoGridBuilder.integrate_scan``."""

    sensor: str
    t_capture: float
    origin_w: np.ndarray  # (3,) float64
    endpoints_w: np.ndarray  # (N, 3) float64
    hit_flags: np.ndarray  # (N,) bool
    valid_mask: np.ndarray  # (N,) bool
    hit_points_w: np.ndarray  # (K, 3) float64
    ranges: np.ndarray
    origin_odom: np.ndarray | None = None
    endpoints_odom: np.ndarray | None = None


class G1DualSensorSimulator:
    """CPU MuJoCo 3.16.0 ``mj_multiRay`` dual head-sensor simulator (D435i + inverted Mid-360)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        mount_cfg: G1HeadSensorMountCfg | None = None,
        *,
        sensor_mode: str = "both",
        degradation_cfg: SensorDegradationCfg | None = None,
        seed: int = 0,
    ) -> None:
        mode_norm = str(sensor_mode).strip().lower()
        if mode_norm not in EGO_SENSOR_MODES:
            raise ValueError(f"Unsupported ego sensor_mode {sensor_mode!r}; expected {EGO_SENSOR_MODES}")
        self.model = model
        self.cfg = mount_cfg or G1HeadSensorMountCfg()
        self.sensor_mode = mode_norm
        self.deg_cfg = degradation_cfg or SensorDegradationCfg(enabled=False)
        self.rng = np.random.default_rng(int(seed))

        self.torso_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.cfg.parent_body))
        if self.torso_body_id < 0:
            raise RuntimeError(f"MuJoCo model missing sensor parent body {self.cfg.parent_body!r}")

        self.z_xml_comp_m = compute_torso_xml_z_compensation(model, torso_body_name=self.cfg.parent_body)
        self._geomgroup = self.cfg.geomgroup_mask()

        # Precompute sensor-to-torso transforms
        self._d435_pos_torso_nom = np.array(
            [self.cfg.d435_pos[0], self.cfg.d435_pos[1], self.cfg.d435_pos[2] + self.z_xml_comp_m],
            dtype=np.float64,
        )
        self._mid360_pos_torso_nom = np.array(
            [self.cfg.mid360_pos[0], self.cfg.mid360_pos[1], self.cfg.mid360_pos[2] + self.z_xml_comp_m],
            dtype=np.float64,
        )
        self._d435_rot_torso_nom = rpy_extrinsic_xyz_to_mat(*self.cfg.d435_rpy)
        self._mid360_rot_torso_nom = rpy_extrinsic_xyz_to_mat(*self.cfg.mid360_rpy)

        w_d, h_d = int(self.cfg.d435_res_wh[0]), int(self.cfg.d435_res_wh[1])
        self._d435_rays_sensor = d435_unit_rays(
            w_d, h_d, self.cfg.d435_fov_h_deg, self.cfg.d435_fov_v_deg
        )
        r_m, a_m = int(self.cfg.mid360_rings_az[0]), int(self.cfg.mid360_rings_az[1])
        self._mid360_rays_sensor = mid360_unit_rays(
            r_m,
            a_m,
            self.cfg.mid360_sensor_el_deg[0],
            self.cfg.mid360_sensor_el_deg[1],
        )

        # Preallocate mj_multiRay buffers
        n_d = int(self._d435_rays_sensor.shape[0])
        n_m = int(self._mid360_rays_sensor.shape[0])
        self._d435_geomid = np.full(n_d, -1, dtype=np.int32)
        self._d435_dist = np.full(n_d, -1.0, dtype=np.float64)
        self._mid360_geomid = np.full(n_m, -1, dtype=np.int32)
        self._mid360_dist = np.full(n_m, -1.0, dtype=np.float64)

        # Thin-pillar (< 0.04 m) geom lookup for optional §3.5 DR
        self._thin_pillar_geoms = np.zeros(max(1, int(model.ngeom)), dtype=bool)
        for gid in range(int(model.ngeom)):
            gtype = int(model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER) and float(model.geom_size[gid, 0]) < self.deg_cfg.mid360_thin_pillar_radius_m:
                self._thin_pillar_geoms[gid] = True

        self._d435_pos_bias = np.zeros(3, dtype=np.float64)
        self._d435_rot_bias = np.eye(3, dtype=np.float64)
        self._mid360_pos_bias = np.zeros(3, dtype=np.float64)
        self._mid360_rot_bias = np.eye(3, dtype=np.float64)
        self._d435_delay_s = 0.0
        self._mid360_delay_s = 0.0
        self._d435_queue: deque[RaycastScanPacket] = deque()
        self._mid360_queue: deque[RaycastScanPacket] = deque()

        self.last_ray_ms = 0.0
        self.last_cluster_ms = 0.0
        self._last_d435_t = -1e9
        self._last_mid360_t = -1e9
        self.last_d435_hits_w: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.last_mid360_hits_w: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self._last_d435_t = -1e9
        self._last_mid360_t = -1e9
        self._d435_queue.clear()
        self._mid360_queue.clear()
        self.last_d435_hits_w = np.zeros((0, 3), dtype=np.float64)
        self.last_mid360_hits_w = np.zeros((0, 3), dtype=np.float64)

        if self.deg_cfg.enabled:
            rp_b = math.radians(self.deg_cfg.mount_rp_bias_deg)
            yw_b = math.radians(self.deg_cfg.mount_yaw_bias_deg)
            pb = self.deg_cfg.mount_pos_bias_m
            self._d435_pos_bias = self.rng.uniform(-pb, pb, size=3)
            self._mid360_pos_bias = self.rng.uniform(-pb, pb, size=3)
            self._d435_rot_bias = rpy_extrinsic_xyz_to_mat(
                float(self.rng.uniform(-rp_b, rp_b)),
                float(self.rng.uniform(-rp_b, rp_b)),
                float(self.rng.uniform(-yw_b, yw_b)),
            )
            self._mid360_rot_bias = rpy_extrinsic_xyz_to_mat(
                float(self.rng.uniform(-rp_b, rp_b)),
                float(self.rng.uniform(-rp_b, rp_b)),
                float(self.rng.uniform(-yw_b, yw_b)),
            )
            self._d435_delay_s = float(self.rng.uniform(*self.deg_cfg.d435_delay_range_s))
            self._mid360_delay_s = float(self.rng.uniform(*self.deg_cfg.mid360_delay_range_s))
        else:
            self._d435_pos_bias = np.zeros(3, dtype=np.float64)
            self._d435_rot_bias = np.eye(3, dtype=np.float64)
            self._mid360_pos_bias = np.zeros(3, dtype=np.float64)
            self._mid360_rot_bias = np.eye(3, dtype=np.float64)
            self._d435_delay_s = 0.0
            self._mid360_delay_s = 0.0

    def sensor_pose_world(self, data: mujoco.MjData, sensor: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(origin_w (3,), rot_w_from_sensor (3, 3))`` in MuJoCo world coordinates."""
        torso_pos = np.asarray(data.xpos[self.torso_body_id], dtype=np.float64)
        torso_rot = np.asarray(data.xmat[self.torso_body_id], dtype=np.float64).reshape(3, 3)
        if sensor == "d435":
            p_loc = self._d435_pos_torso_nom + self._d435_pos_bias
            r_loc = self._d435_rot_torso_nom @ self._d435_rot_bias
        elif sensor == "mid360":
            p_loc = self._mid360_pos_torso_nom + self._mid360_pos_bias
            r_loc = self._mid360_rot_torso_nom @ self._mid360_rot_bias
        else:
            raise ValueError(f"Unknown sensor {sensor!r}")

        if self.deg_cfg.enabled and self.deg_cfg.frame_vib_deg > 0.0:
            vb = math.radians(self.deg_cfg.frame_vib_deg)
            r_vib = rpy_extrinsic_xyz_to_mat(
                float(self.rng.uniform(-vb, vb)),
                float(self.rng.uniform(-vb, vb)),
                float(self.rng.uniform(-vb, vb)),
            )
            r_loc = r_loc @ r_vib

        origin_w = torso_pos + torso_rot @ p_loc
        rot_w = torso_rot @ r_loc
        return origin_w, rot_w

    def _cast_single_sensor(self, data: mujoco.MjData, sensor: str, t_now: float) -> RaycastScanPacket:
        origin_w, rot_w = self.sensor_pose_world(data, sensor)
        if sensor == "d435":
            rays_s = self._d435_rays_sensor
            r_min, r_max = float(self.cfg.d435_range_m[0]), float(self.cfg.d435_range_m[1])
            geomid_buf = self._d435_geomid
            dist_buf = self._d435_dist
        else:
            rays_s = self._mid360_rays_sensor
            r_min, r_max = float(self.cfg.mid360_range_m[0]), float(self.cfg.mid360_range_m[1])
            geomid_buf = self._mid360_geomid
            dist_buf = self._mid360_dist

        nray = int(rays_s.shape[0])
        dirs_w = np.ascontiguousarray(rays_s @ rot_w.T, dtype=np.float64)
        pnt_w = np.ascontiguousarray(origin_w, dtype=np.float64)
        geomid_buf.fill(-1)
        dist_buf.fill(-1.0)

        # MuJoCo 3.16.0 exact 12-argument signature (§3.2):
        # mj_multiRay(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, geomid, dist, normal, nray, cutoff)
        mujoco.mj_multiRay(
            self.model,
            data,
            pnt_w,
            dirs_w.reshape(-1),
            self._geomgroup,
            True,
            self.torso_body_id,
            geomid_buf,
            dist_buf,
            None,
            nray,
            r_max,
        )

        raw_hit = (geomid_buf >= 0) & (dist_buf >= 0.0) & (dist_buf <= r_max)
        too_close = (geomid_buf >= 0) & (dist_buf >= 0.0) & (dist_buf < r_min)
        valid_mask = ~too_close
        hit_flags = raw_hit & (~too_close)
        eff_dist = np.where(hit_flags, dist_buf, r_max).copy()

        # Optional §3.5 Sim2Real sensor degradation DR
        if self.deg_cfg.enabled:
            if sensor == "d435":
                w_d, h_d = int(self.cfg.d435_res_wh[0]), int(self.cfg.d435_res_wh[1])
                sigma = self.deg_cfg.d435_noise_c0_m + self.deg_cfg.d435_noise_c2_m * np.square(eff_dist)
                eff_dist[hit_flags] = np.clip(
                    eff_dist[hit_flags] + self.rng.normal(0.0, sigma[hit_flags]),
                    r_min,
                    r_max,
                )
                # Edge flying pixels on depth discontinuities
                d_img = eff_dist.reshape(h_d, w_d)
                gx = np.zeros_like(d_img)
                gy = np.zeros_like(d_img)
                gx[:, 1:] = np.abs(d_img[:, 1:] - d_img[:, :-1])
                gy[1:, :] = np.abs(d_img[1:, :] - d_img[:-1, :])
                edge_mask = ((gx > 0.25) | (gy > 0.25)).reshape(-1) & hit_flags
                if bool(np.any(edge_mask)):
                    fly_sel = edge_mask & (self.rng.random(nray) < self.deg_cfg.d435_edge_fly_prob)
                    amp = self.deg_cfg.d435_edge_fly_amp_m
                    eff_dist[fly_sel] = np.clip(
                        eff_dist[fly_sel] + self.rng.uniform(-amp, amp, size=int(np.count_nonzero(fly_sel))),
                        r_min,
                        r_max,
                    )
                # Random patch dropout holes (5-15%)
                target_hole = float(self.rng.uniform(*self.deg_cfg.d435_hole_frac_range))
                hole_img = np.zeros((h_d, w_d), dtype=bool)
                n_patches = max(1, round(target_hole * w_d * h_d / 12.0))
                for _ in range(n_patches):
                    cy_p = int(self.rng.integers(0, h_d))
                    cx_p = int(self.rng.integers(0, w_d))
                    hy_p = int(self.rng.integers(1, 3))
                    hx_p = int(self.rng.integers(1, 4))
                    hole_img[max(0, cy_p - hy_p) : min(h_d, cy_p + hy_p + 1), max(0, cx_p - hx_p) : min(w_d, cx_p + hx_p + 1)] = True
                holes_flat = hole_img.reshape(-1)
                valid_mask &= ~holes_flat
                hit_flags &= ~holes_flat
            else:
                eff_dist[hit_flags] = np.clip(
                    eff_dist[hit_flags]
                    + self.rng.normal(0.0, self.deg_cfg.mid360_noise_std_m, size=int(np.count_nonzero(hit_flags))),
                    r_min,
                    r_max,
                )
                drop_frac = float(self.rng.uniform(*self.deg_cfg.mid360_drop_frac_range))
                drop_mask = self.rng.random(nray) < drop_frac
                hit_gids = np.maximum(0, geomid_buf)
                thin_hit = hit_flags & self._thin_pillar_geoms[hit_gids]
                if bool(np.any(thin_hit)):
                    drop_mask |= thin_hit & (self.rng.random(nray) < self.deg_cfg.mid360_thin_pillar_miss_prob)
                valid_mask &= ~drop_mask
                hit_flags &= ~drop_mask

        endpoints_w = origin_w[None, :] + eff_dist[:, None] * dirs_w
        hit_pts_w = endpoints_w[hit_flags & valid_mask].copy()
        return RaycastScanPacket(
            sensor=sensor,
            t_capture=float(t_now),
            origin_w=origin_w.copy(),
            endpoints_w=endpoints_w,
            hit_flags=hit_flags.copy(),
            valid_mask=valid_mask.copy(),
            hit_points_w=hit_pts_w,
            ranges=eff_dist,
        )

    def _cast_packet(
        self, data: mujoco.MjData, sensor: str, now: float,
        torso_odom: tuple[np.ndarray, np.ndarray] | None,
    ) -> RaycastScanPacket:
        t_start = time.perf_counter()
        packet = self._cast_single_sensor(data, sensor, now)
        if torso_odom is not None:
            pos, rotation = torso_odom
            if sensor == "d435":
                mount, orient, rays = self._d435_pos_torso_nom, self._d435_rot_torso_nom, self._d435_rays_sensor
            else:
                mount, orient, rays = self._mid360_pos_torso_nom, self._mid360_rot_torso_nom, self._mid360_rays_sensor
            packet.origin_odom = pos + rotation @ mount
            dirs = rays @ (rotation @ orient).T
            packet.endpoints_odom = packet.origin_odom + packet.ranges[:, None] * dirs
        self.last_ray_ms += (time.perf_counter() - t_start) * 1e3
        return packet

    def step_scans(
        self, data: mujoco.MjData, t_now: float,
        torso_odom: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[RaycastScanPacket]:
        """Advance multi-rate sensors (30 Hz D435i, 10 Hz Mid-360) and release ready scan packets."""
        self.last_ray_ms = 0.0
        if self.sensor_mode == "none":
            return []

        t_f = float(t_now)
        ready: list[RaycastScanPacket] = []

        if self.sensor_mode in ("d435", "both"):
            dt_d435 = 1.0 / max(self.cfg.d435_hz, 1.0)
            if (t_f - self._last_d435_t) >= (dt_d435 - 1e-6) or t_f < self._last_d435_t - 1e-6:
                elapsed = t_f - self._last_d435_t
                self._last_d435_t = self._last_d435_t + dt_d435 if dt_d435 - 1e-6 <= elapsed < 2 * dt_d435 else t_f
                pkt = self._cast_packet(data, "d435", t_f, torso_odom)
                if self._d435_delay_s <= 1e-6:
                    ready.append(pkt)
                else:
                    self._d435_queue.append(pkt)
            while self._d435_queue and (t_f - self._d435_queue[0].t_capture) >= (self._d435_delay_s - 1e-6):
                ready.append(self._d435_queue.popleft())

        if self.sensor_mode in ("mid360", "both"):
            dt_mid = 1.0 / max(self.cfg.mid360_hz, 1.0)
            if (t_f - self._last_mid360_t) >= (dt_mid - 1e-6) or t_f < self._last_mid360_t - 1e-6:
                elapsed = t_f - self._last_mid360_t
                self._last_mid360_t = self._last_mid360_t + dt_mid if dt_mid - 1e-6 <= elapsed < 2 * dt_mid else t_f
                pkt = self._cast_packet(data, "mid360", t_f, torso_odom)
                if self._mid360_delay_s <= 1e-6:
                    ready.append(pkt)
                else:
                    self._mid360_queue.append(pkt)
            while self._mid360_queue and (t_f - self._mid360_queue[0].t_capture) >= (self._mid360_delay_s - 1e-6):
                ready.append(self._mid360_queue.popleft())

        for pkt in ready:
            if pkt.sensor == "d435":
                self.last_d435_hits_w = pkt.hit_points_w
            elif pkt.sensor == "mid360":
                self.last_mid360_hits_w = pkt.hit_points_w
        return ready

    @staticmethod
    def packet_to_live_stance_frame(
        pkt: RaycastScanPacket,
        p_stance_w: np.ndarray,
        psi_stance_w: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Express a scan packet's valid rays in live gravity-leveled ``F_stance``."""
        ps = np.asarray(p_stance_w, dtype=np.float64).reshape(-1)
        px, py = float(ps[0]), float(ps[1])
        pz = float(ps[2]) if ps.size >= 3 else 0.0
        c = math.cos(float(psi_stance_w))
        s = math.sin(float(psi_stance_w))

        origin = pkt.origin_w if pkt.origin_odom is None else pkt.origin_odom
        endpoints = pkt.endpoints_w if pkt.endpoints_odom is None else pkt.endpoints_odom
        odx = float(origin[0]) - px
        ody = float(origin[1]) - py
        odz = float(origin[2]) - pz
        origin_st = np.array([c * odx + s * ody, -s * odx + c * ody, odz], dtype=np.float32)

        vm = pkt.valid_mask
        ep_w = endpoints[vm]
        hits = pkt.hit_flags[vm]
        edx = ep_w[:, 0] - px
        edy = ep_w[:, 1] - py
        edz = ep_w[:, 2] - pz
        ep_st = np.empty((ep_w.shape[0], 3), dtype=np.float32)
        ep_st[:, 0] = (c * edx + s * edy).astype(np.float32)
        ep_st[:, 1] = (-s * edx + c * edy).astype(np.float32)
        ep_st[:, 2] = edz.astype(np.float32)
        return origin_st, ep_st, hits

    def update_ego_grid(
        self,
        data: mujoco.MjData,
        grid_builder: LocalEgoGridBuilder,
        *,
        t_now: float,
        dt: float,
        p_stance_true_w: np.ndarray,
        psi_stance_true_w: float,
        dpsi_slip: float = 0.0,
        stance_switched: bool = False,
        step_delta_xy: np.ndarray | Sequence[float] | None = None,
        step_delta_yaw: float = 0.0,
        torso_odom: tuple[np.ndarray, np.ndarray] | None = None,
        dynamic_only: bool = False,
        azimuth_fold_clearing: bool | None = None,
        extract_tubes: bool = True,
        cpa_tracker: Any = None,
    ) -> list[DynamicObstacleTube]:
        """Roll BEV grid on stance switch, decay confidence, and fuse scans in ``F_stance_td``."""
        if stance_switched and step_delta_xy is not None:
            grid_builder.roll_on_stance_switch(step_delta_xy, float(step_delta_yaw))
            if cpa_tracker is not None:
                cpa_tracker.roll_on_stance_switch(step_delta_xy, float(step_delta_yaw))
        if dt > 0.0:
            grid_builder.decay_step(dt)
            if cpa_tracker is not None:
                cpa_tracker.decay(dt)

        use_az_fold = bool(dynamic_only) if azimuth_fold_clearing is None else bool(azimuth_fold_clearing)
        packets = self.step_scans(data, t_now, torso_odom)
        for pkt in packets:
            orig_st, ep_st, hits = self.packet_to_live_stance_frame(
                pkt, p_stance_true_w, psi_stance_true_w
            )
            grid_builder.integrate_scan(
                orig_st,
                ep_st,
                hits,
                sensor=pkt.sensor,
                dpsi_slip=float(dpsi_slip),
                azimuth_fold_clearing=use_az_fold,
            )
            if cpa_tracker is not None:
                cpa_tracker.observe_scan(
                    orig_st,
                    ep_st,
                    hits,
                    sensor=pkt.sensor,
                    dpsi_slip=float(dpsi_slip),
                    ground_plane=grid_builder.last_ground_plane,
                )
        if cpa_tracker is not None:
            t_cluster = time.perf_counter()
            tubes = cpa_tracker.get_dynamic_tubes(grid_builder, t_now=float(t_now))
            self.last_cluster_ms = (time.perf_counter() - t_cluster) * 1e3
            return tubes
        if not extract_tubes:
            self.last_cluster_ms = 0.0
            return []
        t_cluster = time.perf_counter()
        if dynamic_only:
            tubes = grid_builder.extract_dynamic_obstacle_tubes(t_now=float(t_now))
        else:
            tubes = grid_builder.extract_bounded_obstacle_tubes(t_now=float(t_now))
        self.last_cluster_ms = (time.perf_counter() - t_cluster) * 1e3
        return tubes


# ---------------------------------------------------------------------------
# MjSpec Multi-Obstacle Injector, Mocap Mover & Physical Contact Counter (§4.3.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EgoSceneObstacle:
    """Physical obstacle primitive (cylinder or box) for ``MjSpec`` injection in ``sim2sim.py``."""

    name: str
    shape: str  # "cylinder" | "box"
    pos_xy: tuple[float, float]
    height: float = 1.70
    radius: float = 0.20  # used when shape == "cylinder"
    half_extents_xy: tuple[float, float] = (0.20, 0.20)  # used when shape == "box"
    yaw: float = 0.0
    is_dynamic: bool = False
    motion_kind: str = "static"  # "static" | "linear_patrol" | "stop_and_go"
    vel_xy: tuple[float, float] = (0.0, 0.0)
    patrol_period_s: float = 8.0
    stop_window_s: tuple[float, float] = (-1.0, -1.0)
    rgba: tuple[float, float, float, float] | None = None

    def resolved_rgba(self) -> tuple[float, float, float, float]:
        if self.rgba is not None:
            return self.rgba
        if self.is_dynamic:
            return (0.15, 0.78, 0.88, 1.0)
        if self.height <= G1_LOW_OBS_HEIGHT_MAX + 1e-6:
            return (0.94, 0.76, 0.16, 1.0)
        if self.shape == "box":
            return (0.42, 0.48, 0.58, 1.0)
        return (0.86, 0.30, 0.24, 1.0)

    def eval_xy_vel(self, t: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Evaluate world ``((x, y), (vx, vy))`` at simulation time ``t >= 0``."""
        x0, y0 = float(self.pos_xy[0]), float(self.pos_xy[1])
        if not self.is_dynamic or self.motion_kind == "static":
            return (x0, y0), (0.0, 0.0)

        vx0, vy0 = float(self.vel_xy[0]), float(self.vel_xy[1])
        tf = max(0.0, float(t))

        if self.motion_kind == "stop_and_go":
            t_stop_a, t_stop_b = float(self.stop_window_s[0]), float(self.stop_window_s[1])
            if 0.0 <= t_stop_a < t_stop_b:
                if tf < t_stop_a:
                    dt_eff = tf
                    v_cur = (vx0, vy0)
                elif tf <= t_stop_b:
                    dt_eff = t_stop_a
                    v_cur = (0.0, 0.0)
                else:
                    dt_eff = tf - (t_stop_b - t_stop_a)
                    v_cur = (vx0, vy0)
            else:
                dt_eff = tf
                v_cur = (vx0, vy0)
            period = max(2.0, float(self.patrol_period_s))
            half_p = 0.5 * period
            cyc = dt_eff % period
            if cyc <= half_p:
                return (x0 + vx0 * cyc, y0 + vy0 * cyc), v_cur
            back = period - cyc
            return (x0 + vx0 * back, y0 + vy0 * back), (-v_cur[0], -v_cur[1])

        # Default "linear_patrol": triangle-wave patrol over patrol_period_s
        period = max(2.0, float(self.patrol_period_s))
        half_p = 0.5 * period
        cyc = tf % period
        if cyc <= half_p:
            return (x0 + vx0 * cyc, y0 + vy0 * cyc), (vx0, vy0)
        back = period - cyc
        return (x0 + vx0 * back, y0 + vy0 * back), (-vx0, -vy0)

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": self.shape,
            "pos_xy": [round(float(self.pos_xy[0]), 5), round(float(self.pos_xy[1]), 5)],
            "height": round(float(self.height), 4),
            "radius": round(float(self.radius), 4),
            "half_extents_xy": [round(float(self.half_extents_xy[0]), 4), round(float(self.half_extents_xy[1]), 4)],
            "yaw": round(float(self.yaw), 5),
            "is_dynamic": bool(self.is_dynamic),
            "motion_kind": self.motion_kind,
            "vel_xy": [round(float(self.vel_xy[0]), 4), round(float(self.vel_xy[1]), 4)],
            "patrol_period_s": round(float(self.patrol_period_s), 3),
            "stop_window_s": [round(float(self.stop_window_s[0]), 3), round(float(self.stop_window_s[1]), 3)],
        }


def transform_scene_obstacles(
    obstacles: Sequence[EgoSceneObstacle],
    origin_xy: Sequence[float] | np.ndarray,
    yaw0: float,
) -> list[EgoSceneObstacle]:
    """Rotate & translate canonical corridor obstacles by initial trial ``(origin_xy, yaw0)`` (§4.3.1(4))."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    c = math.cos(float(yaw0))
    s = math.sin(float(yaw0))
    out: list[EgoSceneObstacle] = []
    for ob in obstacles:
        px, py = float(ob.pos_xy[0]), float(ob.pos_xy[1])
        vx, vy = float(ob.vel_xy[0]), float(ob.vel_xy[1])
        out.append(
            EgoSceneObstacle(
                name=ob.name,
                shape=ob.shape,
                pos_xy=(ox + c * px - s * py, oy + s * px + c * py),
                height=ob.height,
                radius=ob.radius,
                half_extents_xy=ob.half_extents_xy,
                yaw=float(ob.yaw) + float(yaw0),
                is_dynamic=ob.is_dynamic,
                motion_kind=ob.motion_kind,
                vel_xy=(c * vx - s * vy, s * vx + c * vy),
                patrol_period_s=ob.patrol_period_s,
                stop_window_s=ob.stop_window_s,
                rgba=ob.rgba,
            )
        )
    return out


def scene_obstacles_cache_key(obstacles: Sequence[EgoSceneObstacle] | None) -> str:
    """Stable SHA-1 cache key for ``_unitree_base_cached`` when ``MjSpec`` obstacles are injected."""
    if not obstacles:
        return ""
    payload = json.dumps([ob.to_cache_dict() for ob in obstacles], sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def inject_obstacles_into_spec(
    spec: mujoco.MjSpec,
    scene_obstacles: Sequence[EgoSceneObstacle],
    *,
    z_base_static_m: float = -0.02,
) -> mujoco.MjSpec:
    """Inject true physical static/mocap ``ego_obs_*`` geoms into ``group=4`` and move ``floor`` to ``group=4`` (§4.3.1)."""
    # 1. Assign floor & rough hfield geoms to dedicated raycast group = 4
    for g in spec.geoms:
        gname = (g.name or "").split("/")[-1]
        if gname == "floor" or gname.startswith("sm_rough_geom_"):
            g.group = EGO_RAYCAST_GEOM_GROUP

    # 2. Inject static embedded geoms (z_base = -0.02 m, height + 0.02 m) and dynamic mocap bodies
    z_embed = float(z_base_static_m)
    embed_pad = max(0.0, -z_embed)
    for idx, ob in enumerate(scene_obstacles):
        geom_name = ob.name if ob.name.startswith("ego_obs_") else f"ego_obs_{idx:02d}_{ob.name}"
        h_nom = max(0.04, float(ob.height))
        h_tot = h_nom + embed_pad
        z_center = z_embed + 0.5 * h_tot
        quat = list(yaw_to_quat_wxyz(ob.yaw))
        rgba = list(ob.resolved_rgba())

        if ob.shape == "cylinder":
            g_type = mujoco.mjtGeom.mjGEOM_CYLINDER
            g_size = [max(0.02, float(ob.radius)), 0.5 * h_tot, 0.0]
        elif ob.shape == "box":
            g_type = mujoco.mjtGeom.mjGEOM_BOX
            g_size = [max(0.02, float(ob.half_extents_xy[0])), max(0.02, float(ob.half_extents_xy[1])), 0.5 * h_tot]
        else:
            raise ValueError(f"Unsupported EgoSceneObstacle shape {ob.shape!r} for {geom_name!r}")

        if ob.is_dynamic:
            b_mocap = spec.worldbody.add_body(
                name=f"ego_mocap_{idx:02d}",
                mocap=True,
                pos=[float(ob.pos_xy[0]), float(ob.pos_xy[1]), z_center],
                quat=quat,
            )
            b_mocap.add_geom(
                name=geom_name,
                type=g_type,
                size=g_size,
                pos=[0.0, 0.0, 0.0],
                group=EGO_RAYCAST_GEOM_GROUP,
                contype=1,
                conaffinity=1,
                rgba=rgba,
                friction=[0.6, 0.005, 0.0001],
            )
        else:
            spec.worldbody.add_geom(
                name=geom_name,
                type=g_type,
                size=g_size,
                pos=[float(ob.pos_xy[0]), float(ob.pos_xy[1]), z_center],
                quat=quat,
                group=EGO_RAYCAST_GEOM_GROUP,
                contype=1,
                conaffinity=1,
                rgba=rgba,
                friction=[0.6, 0.005, 0.0001],
            )
    return spec


class DynamicMocapController:
    """1 kHz kinematic ``mocap_pos`` / ``mocap_quat`` updater for dynamic ``ego_obs_*`` bodies."""

    def __init__(
        self,
        model: mujoco.MjModel,
        scene_obstacles: Sequence[EgoSceneObstacle],
        *,
        z_base_m: float = -0.02,
    ) -> None:
        self._entries: list[tuple[int, float, tuple[float, float, float, float], EgoSceneObstacle]] = []
        embed_pad = max(0.0, -float(z_base_m))
        for idx, ob in enumerate(scene_obstacles):
            if not ob.is_dynamic:
                continue
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"ego_mocap_{idx:02d}")
            if bid < 0:
                continue
            mocap_id = int(model.body_mocapid[bid])
            if mocap_id < 0:
                continue
            h_tot = max(0.04, float(ob.height)) + embed_pad
            z_center = float(z_base_m) + 0.5 * h_tot
            quat = yaw_to_quat_wxyz(ob.yaw)
            self._entries.append((mocap_id, z_center, quat, ob))

    @property
    def has_dynamic(self) -> bool:
        return bool(self._entries)

    def step(self, data: mujoco.MjData, t_sim: float) -> None:
        if not self._entries:
            return
        for mocap_id, z_c, quat, ob in self._entries:
            (px, py), _ = ob.eval_xy_vel(t_sim)
            data.mocap_pos[mocap_id, 0] = px
            data.mocap_pos[mocap_id, 1] = py
            data.mocap_pos[mocap_id, 2] = z_c
            data.mocap_quat[mocap_id] = quat

    def live_obstacle_tubes(self, t_sim: float) -> list[DynamicObstacleTube]:
        """Ground-truth ``DynamicObstacleTube`` list at ``t_sim`` (used only for ``--ego-sensor none`` oracle/clearance metrics)."""
        tubes: list[DynamicObstacleTube] = []
        for idx, (_, _, _, ob) in enumerate(self._entries):
            (px, py), (vx, vy) = ob.eval_xy_vel(t_sim)
            r_eff = ob.radius if ob.shape == "cylinder" else math.hypot(ob.half_extents_xy[0], ob.half_extents_xy[1])
            tubes.append(
                DynamicObstacleTube(
                    pos_xy=np.array([px, py], dtype=np.float64),
                    vel_xy=np.array([vx, vy], dtype=np.float64),
                    radius=float(r_eff),
                    sigma_v=0.04,
                    t0=float(t_sim),
                    height=float(ob.height),
                    obs_id=100 + idx,
                )
            )
        return tubes


class PhysicalObstacleContactTracker:
    """1 kHz ``mj_contactForce`` physical collision counter for ``(robot_geom, ego_obs_* geom)`` pairs (§4.3.1)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        force_thresh_n: float = 1.0,
        debounce_gap_s: float = 0.050,
    ) -> None:
        self.force_thresh_n = float(force_thresh_n)
        self.debounce_gap_s = float(debounce_gap_s)
        self.ego_obs_geoms: set[int] = set()
        self.robot_geoms: set[int] = set()

        for gid in range(int(model.ngeom)):
            gn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").split("/")[-1]
            bid = int(model.geom_bodyid[gid])
            if gn.startswith("ego_obs_"):
                self.ego_obs_geoms.add(gid)
            elif bid > 0 and not gn.startswith("sm_rough_geom_") and gn != "floor":
                self.robot_geoms.add(gid)

        self._f6 = np.zeros(6, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.contact_steps_1khz: int = 0
        self.collision_events: int = 0
        self.peak_normal_force_n: float = 0.0
        self.peak_normal_impulse_ns: float = 0.0
        self.total_normal_impulse_ns: float = 0.0
        self._last_contact_t: float = -1e9
        self._cur_event_impulse_ns: float = 0.0
        self._in_event: bool = False

    def step_1khz(self, model: mujoco.MjModel, data: mujoco.MjData, dt_sim: float = 0.001) -> float:
        """Inspect ``data.contact[:data.ncon]`` for 1 ms step and return total normal force ``f_n`` [N] against ``ego_obs_*``."""
        if not self.ego_obs_geoms:
            return 0.0

        ncon = int(data.ncon)
        fn_sum = 0.0
        fn_max = 0.0
        for i in range(ncon):
            con = data.contact[i]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            is_pair = (g1 in self.ego_obs_geoms and g2 in self.robot_geoms) or (
                g2 in self.ego_obs_geoms and g1 in self.robot_geoms
            )
            if not is_pair:
                continue
            self._f6.fill(0.0)
            mujoco.mj_contactForce(model, data, i, self._f6)
            fn = abs(float(self._f6[0]))
            if math.isfinite(fn):
                fn_sum += fn
                fn_max = max(fn_max, fn)

        t_cur = float(data.time)
        if fn_max > self.force_thresh_n:
            self.contact_steps_1khz += 1
            imp = fn_sum * float(dt_sim)
            self.total_normal_impulse_ns += imp
            self.peak_normal_force_n = max(self.peak_normal_force_n, fn_max)

            if (not self._in_event) or ((t_cur - self._last_contact_t) >= self.debounce_gap_s):
                self.collision_events += 1
                self._cur_event_impulse_ns = imp
                self._in_event = True
            else:
                self._cur_event_impulse_ns += imp
            self.peak_normal_impulse_ns = max(self.peak_normal_impulse_ns, self._cur_event_impulse_ns)
            self._last_contact_t = t_cur
        elif self._in_event and (t_cur - self._last_contact_t) >= self.debounce_gap_s:
            self._in_event = False
            self._cur_event_impulse_ns = 0.0

        return fn_sum

    def to_dict(self) -> dict[str, Any]:
        return {
            "physical_contact_steps_1khz": int(self.contact_steps_1khz),
            "physical_collision_events": int(self.collision_events),
            "physical_collision": bool(self.collision_events > 0 or self.contact_steps_1khz > 0),
            "peak_normal_force_n": round(float(self.peak_normal_force_n), 4),
            "peak_normal_impulse_ns": round(float(self.peak_normal_impulse_ns), 5),
            "total_normal_impulse_ns": round(float(self.total_normal_impulse_ns), 5),
        }


# ---------------------------------------------------------------------------
# Top-Right 160x160 BEV Picture-in-Picture (PiP) Compositor (§4.3.4)
# ---------------------------------------------------------------------------


def _draw_circle_outline_rgb(
    canvas: np.ndarray,
    cx_px: float,
    cy_px: float,
    rad_px: float,
    color_u8: tuple[int, int, int],
) -> None:
    h, w, _ = canvas.shape
    n_ang = max(16, round(2.0 * math.pi * max(rad_px, 2.0)))
    angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    xs = np.rint(cx_px + rad_px * np.cos(angs)).astype(np.int32)
    ys = np.rint(cy_px + rad_px * np.sin(angs)).astype(np.int32)
    in_b = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    canvas[ys[in_b], xs[in_b]] = color_u8


def _draw_disc_rgb(
    canvas: np.ndarray,
    cx_px: int,
    cy_px: int,
    rad_px: int,
    color_u8: tuple[int, int, int],
) -> None:
    h, w, _ = canvas.shape
    y0 = max(0, cy_px - rad_px)
    y1 = min(h, cy_px + rad_px + 1)
    x0 = max(0, cx_px - rad_px)
    x1 = min(w, cx_px + rad_px + 1)
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx_px) ** 2 + (yy - cy_px) ** 2 <= rad_px * rad_px
    canvas[y0:y1, x0:x1][mask] = color_u8


def _draw_line_rgb(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color_u8: tuple[int, int, int],
) -> None:
    h, w, _ = canvas.shape
    n = max(abs(x1 - x0), abs(y1 - y0), 1) + 1
    xs = np.rint(np.linspace(x0, x1, n)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, n)).astype(np.int32)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    canvas[ys[ok], xs[ok]] = color_u8


def render_bev_pip_onto_frame(
    frame_rgb: np.ndarray,
    grid_4x64x64: np.ndarray,
    *,
    local_tubes: Sequence[DynamicObstacleTube] = (),
    p_td_odom: np.ndarray | None = None,
    psi_td_odom: float = 0.0,
    p_left_odom: np.ndarray | None = None,
    p_right_odom: np.ndarray | None = None,
    planned_steps_odom: Sequence[FootstepTarget] = (),
    tier_name: str = "",
    pip_size: int = 160,
    margin_px: int = 10,
) -> np.ndarray:
    """Composite a ``160x160`` top-right BEV PiP overlay onto an RGB video frame (§4.3.4).

    Orientation: robot forward ``+X`` points UP in the PiP, robot left ``+Y`` points LEFT.
    Color coding:
      - ``vis_conf`` shadow / blind spot: dark gray-black gradient; observed free space: slate gray;
      - ``occ_low``: bright yellow;
      - ``occ_body``: bright red;
      - bounded obstacle clusters: white circle outlines;
      - current dual feet & planned ``u_1..u_K`` footsteps: cyan (left) / orange (right) + step polyline;
      - top-left status pill inside PiP: green = ``HOLD_STEP``, amber = ``REPLAN``, blue = ``DS_STOP``.
    """
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] < 3:
        return frame_rgb
    fh, fw, _ = frame_rgb.shape
    sz = min(int(pip_size), fh - 2 * margin_px, fw - 2 * margin_px)
    if sz < 48:
        return frame_rgb

    occ_low = np.asarray(grid_4x64x64[0], dtype=np.float32)  # (Nx=64, Ny=64)
    occ_body = np.asarray(grid_4x64x64[1], dtype=np.float32)
    vis_conf = np.asarray(grid_4x64x64[3], dtype=np.float32)
    nx, ny = occ_low.shape

    # Map BEV pixel rows [0..sz-1] -> ix [nx-1..0] (+X up), cols [0..sz-1] -> iy [ny-1..0] (+Y left)
    row_ix = np.clip((nx - 1) - (np.arange(sz, dtype=np.int32) * nx) // sz, 0, nx - 1)
    col_iy = np.clip((ny - 1) - (np.arange(sz, dtype=np.int32) * ny) // sz, 0, ny - 1)
    ol_img = occ_low[np.ix_(row_ix, col_iy)]
    ob_img = occ_body[np.ix_(row_ix, col_iy)]
    vc_img = vis_conf[np.ix_(row_ix, col_iy)]

    # Base gray-black visibility gradient (unobserved 0.0 -> [18, 20, 26], observed 1.0 -> [62, 68, 80])
    pip = np.empty((sz, sz, 3), dtype=np.uint8)
    pip[:, :, 0] = np.clip(18.0 + 44.0 * vc_img, 0.0, 255.0).astype(np.uint8)
    pip[:, :, 1] = np.clip(20.0 + 48.0 * vc_img, 0.0, 255.0).astype(np.uint8)
    pip[:, :, 2] = np.clip(26.0 + 54.0 * vc_img, 0.0, 255.0).astype(np.uint8)

    # Blend occ_low (yellow: [245, 210, 35])
    low_m = ol_img > 0.15
    if bool(np.any(low_m)):
        a_l = np.clip(ol_img[low_m], 0.0, 1.0)
        pip[low_m, 0] = np.clip((1.0 - a_l) * pip[low_m, 0] + a_l * 245.0, 0.0, 255.0).astype(np.uint8)
        pip[low_m, 1] = np.clip((1.0 - a_l) * pip[low_m, 1] + a_l * 210.0, 0.0, 255.0).astype(np.uint8)
        pip[low_m, 2] = np.clip((1.0 - a_l) * pip[low_m, 2] + a_l * 35.0, 0.0, 255.0).astype(np.uint8)

    # Blend occ_body (red: [240, 58, 48]) on top of occ_low
    body_m = ob_img > 0.15
    if bool(np.any(body_m)):
        a_b = np.clip(ob_img[body_m], 0.0, 1.0)
        pip[body_m, 0] = np.clip((1.0 - a_b) * pip[body_m, 0] + a_b * 240.0, 0.0, 255.0).astype(np.uint8)
        pip[body_m, 1] = np.clip((1.0 - a_b) * pip[body_m, 1] + a_b * 58.0, 0.0, 255.0).astype(np.uint8)
        pip[body_m, 2] = np.clip((1.0 - a_b) * pip[body_m, 2] + a_b * 48.0, 0.0, 255.0).astype(np.uint8)

    x_min, x_span = -1.00, 4.48
    y_min, y_span = -2.24, 4.48
    px_per_m = float(sz) / 4.48

    def _xy_to_px(lx: float, ly: float) -> tuple[int, int]:
        # +X up -> row decreases; +Y left -> col decreases
        r_f = (1.0 - (lx - x_min) / x_span) * (sz - 1)
        c_f = (1.0 - (ly - y_min) / y_span) * (sz - 1)
        return round(c_f), round(r_f)

    # Subtle crosshair at F_stance_td origin (0, 0)
    ox_px, oy_px = _xy_to_px(0.0, 0.0)
    _draw_line_rgb(pip, max(0, ox_px - 4), oy_px, min(sz - 1, ox_px + 4), oy_px, (115, 125, 140))
    _draw_line_rgb(pip, ox_px, max(0, oy_px - 4), ox_px, min(sz - 1, oy_px + 4), (115, 125, 140))

    # Draw clustered obstacle circles (white outline; cyan velocity vector if moving)
    for ob in local_tubes:
        cx_px, cy_px = _xy_to_px(float(ob.pos_xy[0]), float(ob.pos_xy[1]))
        rad_px = max(2.0, float(ob.radius) * px_per_m)
        _draw_circle_outline_rgb(pip, float(cx_px), float(cy_px), rad_px, (245, 248, 255))
        vmag = math.hypot(float(ob.vel_xy[0]), float(ob.vel_xy[1]))
        if vmag > 0.08:
            ex_px, ey_px = _xy_to_px(
                float(ob.pos_xy[0]) + 0.5 * float(ob.vel_xy[0]),
                float(ob.pos_xy[1]) + 0.5 * float(ob.vel_xy[1]),
            )
            _draw_line_rgb(pip, cx_px, cy_px, ex_px, ey_px, (70, 240, 240))

    # Draw current dual feet and planned u_1..u_K footsteps in F_stance_td
    if p_td_odom is not None:
        ptd = np.asarray(p_td_odom, dtype=np.float64)
        if p_left_odom is not None:
            pl_loc, _ = world_to_local_pose_np(p_left_odom, psi_td_odom, ptd, psi_td_odom)
            lx_p, ly_p = _xy_to_px(float(pl_loc[0]), float(pl_loc[1]))
            _draw_disc_rgb(pip, lx_p, ly_p, 2, (90, 210, 255))
        if p_right_odom is not None:
            pr_loc, _ = world_to_local_pose_np(p_right_odom, psi_td_odom, ptd, psi_td_odom)
            rx_p, ry_p = _xy_to_px(float(pr_loc[0]), float(pr_loc[1]))
            _draw_disc_rgb(pip, rx_p, ry_p, 2, (255, 165, 70))

        prev_px: tuple[int, int] | None = (ox_px, oy_px)
        for k_idx, st_k in enumerate(planned_steps_odom):
            sk_loc, _ = world_to_local_pose_np(st_k.pos, st_k.yaw, ptd, psi_td_odom)
            sx_p, sy_p = _xy_to_px(float(sk_loc[0]), float(sk_loc[1]))
            if prev_px is not None:
                _draw_line_rgb(pip, prev_px[0], prev_px[1], sx_p, sy_p, (180, 235, 190))
            col_s = (40, 195, 255) if st_k.foot == FOOT_LEFT else (255, 140, 45)
            _draw_disc_rgb(pip, sx_p, sy_p, 3 if k_idx == 0 else 2, col_s)
            prev_px = (sx_p, sy_p)

    # Top-left status indicator bar (HOLD_STEP = green, DS_STOP = blue, REPLAN = amber)
    if tier_name == "hold_step":
        pill_col = (46, 214, 115)
    elif tier_name == "ds_stop":
        pill_col = (80, 165, 245)
    else:
        pill_col = (245, 175, 45)
    pip[4:11, 4:20] = pill_col

    # Crisp 1-px border
    pip[0, :] = (210, 218, 230)
    pip[-1, :] = (210, 218, 230)
    pip[:, 0] = (210, 218, 230)
    pip[:, -1] = (210, 218, 230)

    out = frame_rgb.copy()
    y0 = margin_px
    x0 = fw - margin_px - sz
    out[y0 : y0 + sz, x0 : x0 + sz, :3] = pip
    return out


__all__ = [
    "EGO_RAYCAST_GEOM_GROUP",
    "EGO_SENSOR_MODES",
    "G1_UNITREE_TORSO_Z_FROM_PELVIS_M",
    "DynamicMocapController",
    "EgoSceneObstacle",
    "G1DualSensorSimulator",
    "G1HeadSensorMountCfg",
    "PhysicalObstacleContactTracker",
    "RaycastScanPacket",
    "SensorDegradationCfg",
    "compute_torso_xml_z_compensation",
    "inject_obstacles_into_spec",
    "render_bev_pip_onto_frame",
    "rpy_extrinsic_xyz_to_mat",
    "scene_obstacles_cache_key",
    "transform_scene_obstacles",
    "yaw_to_quat_wxyz",
]
