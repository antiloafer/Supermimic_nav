"""Batched analytic range generation with the deployment BEV fusion contract."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch

from supermimic.envs.ego_clutter_generator import cylinder_rays
from supermimic.envs.ego_grid_torch import (
    _HAS_TRITON,
    BatchedTorchEgoGrid,
    fuse_grid_scans,
)
from supermimic.kinematics.ego_sensor_geometry import (
    G1HeadSensorMountCfg,
    SensorDegradationCfg,
    d435_unit_rays,
    mid360_unit_rays,
    rpy_extrinsic_xyz_to_mat,
)
from supermimic.planner.ego_grid import LocalEgoGridBuilder, LocalEgoGridCfg

if _HAS_TRITON:
    import triton
    import triton.language as tl


def _normalize_device(device: str | torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _rpy_extrinsic_xyz_to_mat_torch(angles: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3)`` extrinsic XYZ ``(roll, pitch, yaw)`` to ``(..., 3, 3)`` rotation matrices."""
    cr = torch.cos(angles[..., 0])
    sr = torch.sin(angles[..., 0])
    cp = torch.cos(angles[..., 1])
    sp = torch.sin(angles[..., 1])
    cy = torch.cos(angles[..., 2])
    sy = torch.sin(angles[..., 2])

    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr

    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _world_to_stance_td(
    origin_w: torch.Tensor,
    endpoints_w: torch.Tensor,
    stance_pos: torch.Tensor,
    c_yaw: torch.Tensor,
    s_yaw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform batched world-frame scan ``(origin_w, endpoints_w)`` into ``F_stance_td``."""
    do = origin_w - stance_pos
    ox = c_yaw * do[:, 0] + s_yaw * do[:, 1]
    oy = -s_yaw * do[:, 0] + c_yaw * do[:, 1]
    origins_td = torch.stack((ox, oy, do[:, 2]), dim=-1)

    dp = endpoints_w - stance_pos.unsqueeze(1)
    cu = c_yaw.unsqueeze(1)
    su = s_yaw.unsqueeze(1)
    px = cu * dp[..., 0] + su * dp[..., 1]
    py = -su * dp[..., 0] + cu * dp[..., 1]
    endpoints_td = torch.stack((px, py, dp[..., 2]), dim=-1)
    return origins_td, endpoints_td


# ---------------------------------------------------------------------------
# Fused Triton Kernels for Raycasting, Endpoint Projection, & Ring Delivery
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _cylinder_rays_rot_kernel(
        orig_ptr,
        rot_ptr,
        rays_ptr,
        cols_ptr,
        dist_ptr,
        ids_ptr,
        R,
        K,
        max_range,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        rb = tl.program_id(1)
        r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R

        o_base = b * 3
        ox = tl.load(orig_ptr + o_base + 0)
        oy = tl.load(orig_ptr + o_base + 1)
        oz = tl.load(orig_ptr + o_base + 2)

        rot_base = b * 9
        r00 = tl.load(rot_ptr + rot_base + 0)
        r01 = tl.load(rot_ptr + rot_base + 1)
        r02 = tl.load(rot_ptr + rot_base + 2)
        r10 = tl.load(rot_ptr + rot_base + 3)
        r11 = tl.load(rot_ptr + rot_base + 4)
        r12 = tl.load(rot_ptr + rot_base + 5)
        r20 = tl.load(rot_ptr + rot_base + 6)
        r21 = tl.load(rot_ptr + rot_base + 7)
        r22 = tl.load(rot_ptr + rot_base + 8)

        rx = tl.load(rays_ptr + r_offs * 3 + 0, mask=r_mask, other=0.0)
        ry = tl.load(rays_ptr + r_offs * 3 + 1, mask=r_mask, other=0.0)
        rz = tl.load(rays_ptr + r_offs * 3 + 2, mask=r_mask, other=0.0)

        dx = r00 * rx + r01 * ry + r02 * rz
        dy = r10 * rx + r11 * ry + r12 * rz
        dz = r20 * rx + r21 * ry + r22 * rz

        a = tl.maximum(dx * dx + dy * dy, 1e-9)
        dz_ok = tl.abs(dz) > 1e-8
        dz_safe = tl.where(dz_ok, dz, 1e-8)
        t_bot = -oz / dz_safe
        bot_ok = dz_ok & (t_bot >= 0.0)

        inf_val = float("inf")
        best_dist = tl.full((BLOCK_R,), inf_val, dtype=tl.float32)
        best_id = tl.zeros((BLOCK_R,), dtype=tl.int32)

        col_b_base = b * K * 6
        for k in range(K):
            c_off = col_b_base + k * 6
            rad = tl.load(cols_ptr + c_off + 2)
            if rad > 0.0:
                col_x = tl.load(cols_ptr + c_off + 0)
                col_y = tl.load(cols_ptr + c_off + 1)
                cx_x = ox - col_x
                cx_y = oy - col_y
                c_dist2 = cx_x * cx_x + cx_y * cx_y
                reach = max_range + rad + 0.02
                if c_dist2 <= reach * reach:
                    h = tl.load(cols_ptr + c_off + 3)
                    r2 = rad * rad
                    c_val = c_dist2 - r2
                    b_val = dx * cx_x + dy * cx_y
                    disc = b_val * b_val - a * c_val
                    root = tl.sqrt(tl.maximum(disc, 0.0))

                    t1 = (-b_val - root) / a
                    z1 = oz + t1 * dz
                    v1 = (disc >= 0.0) & (t1 >= 0.0) & (z1 >= 0.0) & (z1 <= h)
                    t_cyl = tl.where(v1, t1, inf_val)

                    t2 = (-b_val + root) / a
                    z2 = oz + t2 * dz
                    v2 = (disc >= 0.0) & (t2 >= 0.0) & (z2 >= 0.0) & (z2 <= h)
                    t_cyl = tl.minimum(t_cyl, tl.where(v2, t2, inf_val))

                    x3 = cx_x + t_bot * dx
                    y3 = cx_y + t_bot * dy
                    v3 = bot_ok & (x3 * x3 + y3 * y3 <= r2)
                    t_cyl = tl.minimum(t_cyl, tl.where(v3, t_bot, inf_val))

                    t4 = (h - oz) / dz_safe
                    x4 = cx_x + t4 * dx
                    y4 = cx_y + t4 * dy
                    v4 = dz_ok & (t4 >= 0.0) & (x4 * x4 + y4 * y4 <= r2)
                    t_cyl = tl.minimum(t_cyl, tl.where(v4, t4, inf_val))

                    better = t_cyl < best_dist
                    best_dist = tl.where(better, t_cyl, best_dist)
                    best_id = tl.where(better, k, best_id)

        ground = tl.where(dz < -1e-8, t_bot, inf_val)
        hit_cyl = best_dist <= ground
        out_id = tl.where(hit_cyl, best_id, -2)
        out_dist = tl.minimum(best_dist, ground)
        in_range = out_dist <= max_range
        out_id = tl.where(in_range, out_id, -1)
        out_dist = tl.minimum(out_dist, max_range)

        out_offs = b * R + r_offs
        tl.store(dist_ptr + out_offs, out_dist, mask=r_mask)
        tl.store(ids_ptr + out_offs, out_id.to(tl.int64), mask=r_mask)

    @triton.jit
    def _endpoints_from_ranges_kernel(
        orig_ptr,
        rot_ptr,
        rays_ptr,
        ranges_ptr,
        stance_pos_ptr,
        c_yaw_ptr,
        s_yaw_ptr,
        out_orig_ptr,
        out_ep_ptr,
        R,
        TO_STANCE_TD: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        rb = tl.program_id(1)
        r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R

        o_base = b * 3
        ox = tl.load(orig_ptr + o_base + 0)
        oy = tl.load(orig_ptr + o_base + 1)
        oz = tl.load(orig_ptr + o_base + 2)

        rot_base = b * 9
        r00 = tl.load(rot_ptr + rot_base + 0)
        r01 = tl.load(rot_ptr + rot_base + 1)
        r02 = tl.load(rot_ptr + rot_base + 2)
        r10 = tl.load(rot_ptr + rot_base + 3)
        r11 = tl.load(rot_ptr + rot_base + 4)
        r12 = tl.load(rot_ptr + rot_base + 5)
        r20 = tl.load(rot_ptr + rot_base + 6)
        r21 = tl.load(rot_ptr + rot_base + 7)
        r22 = tl.load(rot_ptr + rot_base + 8)

        rx = tl.load(rays_ptr + r_offs * 3 + 0, mask=r_mask, other=0.0)
        ry = tl.load(rays_ptr + r_offs * 3 + 1, mask=r_mask, other=0.0)
        rz = tl.load(rays_ptr + r_offs * 3 + 2, mask=r_mask, other=0.0)
        rng = tl.load(ranges_ptr + b * R + r_offs, mask=r_mask, other=0.0)

        px = ox + (r00 * rx + r01 * ry + r02 * rz) * rng
        py = oy + (r10 * rx + r11 * ry + r12 * rz) * rng
        pz = oz + (r20 * rx + r21 * ry + r22 * rz) * rng

        if TO_STANCE_TD:
            sx = tl.load(stance_pos_ptr + o_base + 0)
            sy = tl.load(stance_pos_ptr + o_base + 1)
            sz = tl.load(stance_pos_ptr + o_base + 2)
            cy = tl.load(c_yaw_ptr + b)
            syw = tl.load(s_yaw_ptr + b)
            if rb == 0:
                dox = ox - sx
                doy = oy - sy
                tl.store(out_orig_ptr + o_base + 0, cy * dox + syw * doy)
                tl.store(out_orig_ptr + o_base + 1, -syw * dox + cy * doy)
                tl.store(out_orig_ptr + o_base + 2, oz - sz)
            dpx = px - sx
            dpy = py - sy
            px = cy * dpx + syw * dpy
            py = -syw * dpx + cy * dpy
            pz = pz - sz

        ep_off = (b * R + r_offs) * 3
        tl.store(out_ep_ptr + ep_off + 0, px, mask=r_mask)
        tl.store(out_ep_ptr + ep_off + 1, py, mask=r_mask)
        tl.store(out_ep_ptr + ep_off + 2, pz, mask=r_mask)

    @triton.jit
    def _gather_ring_to_stance_td_kernel(
        ring_orig_ptr,
        ring_ep_ptr,
        ring_hits_ptr,
        ring_valid_ptr,
        win_slot_ptr,
        ready_ptr,
        stance_pos_ptr,
        c_yaw_ptr,
        s_yaw_ptr,
        out_orig_ptr,
        out_ep_ptr,
        out_hits_ptr,
        out_valid_ptr,
        B,
        R,
        fixed_slot,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        if tl.load(ready_ptr + b) == 0:
            return
        rb = tl.program_id(1)
        r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R

        slot = fixed_slot if fixed_slot >= 0 else tl.load(win_slot_ptr + b)

        sx = tl.load(stance_pos_ptr + b * 3 + 0)
        sy = tl.load(stance_pos_ptr + b * 3 + 1)
        sz = tl.load(stance_pos_ptr + b * 3 + 2)
        cy = tl.load(c_yaw_ptr + b)
        syw = tl.load(s_yaw_ptr + b)

        if rb == 0:
            ro_base = (slot * B + b) * 3
            ox = tl.load(ring_orig_ptr + ro_base + 0) - sx
            oy = tl.load(ring_orig_ptr + ro_base + 1) - sy
            oz = tl.load(ring_orig_ptr + ro_base + 2) - sz
            tl.store(out_orig_ptr + b * 3 + 0, cy * ox + syw * oy)
            tl.store(out_orig_ptr + b * 3 + 1, -syw * ox + cy * oy)
            tl.store(out_orig_ptr + b * 3 + 2, oz)

        src_br = (slot * B + b) * R + r_offs
        dst_br = b * R + r_offs
        src_ep = src_br * 3
        dst_ep = dst_br * 3

        dpx = tl.load(ring_ep_ptr + src_ep + 0, mask=r_mask, other=0.0) - sx
        dpy = tl.load(ring_ep_ptr + src_ep + 1, mask=r_mask, other=0.0) - sy
        dpz = tl.load(ring_ep_ptr + src_ep + 2, mask=r_mask, other=0.0) - sz

        tl.store(out_ep_ptr + dst_ep + 0, cy * dpx + syw * dpy, mask=r_mask)
        tl.store(out_ep_ptr + dst_ep + 1, -syw * dpx + cy * dpy, mask=r_mask)
        tl.store(out_ep_ptr + dst_ep + 2, dpz, mask=r_mask)

        h = tl.load(ring_hits_ptr + src_br, mask=r_mask, other=0)
        v = tl.load(ring_valid_ptr + src_br, mask=r_mask, other=0)
        tl.store(out_hits_ptr + dst_br, h, mask=r_mask)
        tl.store(out_valid_ptr + dst_br, v, mask=r_mask)


class BatchedGpuCylinderSensors:
    """Zero-sync full-GPU batched analytic D435i + Mid-360 sensors with ring-buffered DR delays."""

    def __init__(
        self,
        batch: int,
        device: str | torch.device,
        seed: int,
        *,
        degradation: bool = True,
        dt: float = 0.02,
        cfg: LocalEgoGridCfg | None = None,
    ) -> None:
        self.batch: int = int(batch)
        self.device: torch.device = _normalize_device(device)
        self.seed: int = int(seed)
        self.dt: float = float(dt)
        self.degradation: bool = bool(degradation)
        self.config: SensorDegradationCfg = SensorDegradationCfg(enabled=self.degradation)
        self.cfg: LocalEgoGridCfg = LocalEgoGridCfg() if cfg is None else cfg
        self.grid: BatchedTorchEgoGrid = BatchedTorchEgoGrid(self.batch, self.device, self.cfg)
        self._use_triton: bool = _HAS_TRITON and self.device.type == "cuda"

        self.gen: torch.Generator = torch.Generator(device=self.device)
        self.gen.manual_seed(self.seed)

        mount = G1HeadSensorMountCfg()
        self.names: tuple[str, str] = ("d435", "mid360")
        self._d435_wh: tuple[int, int] = mount.d435_res_wh
        rays_np = (
            d435_unit_rays(*mount.d435_res_wh, mount.d435_fov_h_deg, mount.d435_fov_v_deg),
            mid360_unit_rays(*mount.mid360_rings_az, *mount.mid360_sensor_el_deg),
        )
        self.rays: tuple[torch.Tensor, torch.Tensor] = tuple(
            torch.tensor(ray, dtype=torch.float32, device=self.device).contiguous()
            for ray in rays_np
        )
        self.orient: tuple[torch.Tensor, torch.Tensor] = tuple(
            torch.tensor(rpy_extrinsic_xyz_to_mat(*rpy), dtype=torch.float32, device=self.device)
            for rpy in (mount.d435_rpy, mount.mid360_rpy)
        )
        self.mount: tuple[torch.Tensor, torch.Tensor] = tuple(
            torch.tensor(
                np.asarray(pos, dtype=np.float64) + np.array((0.0, 0.0, 0.01)),
                dtype=torch.float32,
                device=self.device,
            )
            for pos in (mount.d435_pos, mount.mid360_pos)
        )
        self.hz: tuple[float, float] = (float(mount.d435_hz), float(mount.mid360_hz))
        self.ranges: tuple[tuple[float, float], tuple[float, float]] = (
            mount.d435_range_m,
            mount.mid360_range_m,
        )
        self._delay_ranges_s: tuple[tuple[float, float], tuple[float, float]] = (
            self.config.d435_delay_range_s,
            self.config.mid360_delay_range_s,
        )
        self._min_delay_ticks: tuple[int, int] = tuple(
            round(lo / self.dt) if self.degradation else 0 for lo, _ in self._delay_ranges_s
        )
        self._max_delay_ticks: tuple[int, int] = tuple(
            round(hi / self.dt) if self.degradation else 0 for _, hi in self._delay_ranges_s
        )
        self._ring_slots: tuple[int, int] = tuple(
            max(3, math.ceil(hi * hz) + 2) if self.degradation else 1
            for (_, hi), hz in zip(self._delay_ranges_s, self.hz, strict=True)
        )
        self._angle_bias_scale: torch.Tensor = torch.tensor(
            (
                math.radians(self.config.mount_rp_bias_deg),
                math.radians(self.config.mount_rp_bias_deg),
                math.radians(self.config.mount_yaw_bias_deg),
            ),
            dtype=torch.float32,
            device=self.device,
        )

        # Per-env DR parameters on GPU
        self.pos_bias: torch.Tensor = torch.zeros(
            (2, self.batch, 3), dtype=torch.float32, device=self.device
        )
        self.angle_bias: torch.Tensor = torch.zeros(
            (2, self.batch, 3), dtype=torch.float32, device=self.device
        )
        self.delay_ticks: torch.Tensor = torch.zeros(
            (self.batch, 2), dtype=torch.int64, device=self.device
        )

        # Contiguous stacked GPU ring buffers (n_slots, B, ...) & reusable delivery buffers
        self._ring_deliver: list[torch.Tensor] = []
        self._ring_pending: list[torch.Tensor] = []
        self._ring_origin: list[torch.Tensor] = []
        self._ring_endpoints: list[torch.Tensor] = []
        self._ring_hits: list[torch.Tensor] = []
        self._ring_valid: list[torch.Tensor] = []
        self._deliv_origin: list[torch.Tensor] = []
        self._deliv_endpoints: list[torch.Tensor] = []
        self._deliv_hits: list[torch.Tensor] = []
        self._deliv_valid: list[torch.Tensor] = []
        self._slot_active: list[list[bool]] = []
        self._slot_min_tick: list[list[int]] = []
        self._slot_max_tick: list[list[int]] = []
        for idx, n_slots in enumerate(self._ring_slots):
            n_rays = int(self.rays[idx].shape[0])
            self._ring_deliver.append(
                torch.zeros((n_slots, self.batch), dtype=torch.int64, device=self.device)
            )
            self._ring_pending.append(
                torch.zeros((n_slots, self.batch), dtype=torch.bool, device=self.device)
            )
            self._ring_origin.append(
                torch.zeros((n_slots, self.batch, 3), dtype=torch.float32, device=self.device)
            )
            self._ring_endpoints.append(
                torch.zeros(
                    (n_slots, self.batch, n_rays, 3), dtype=torch.float32, device=self.device
                )
            )
            self._ring_hits.append(
                torch.zeros((n_slots, self.batch, n_rays), dtype=torch.bool, device=self.device)
            )
            self._ring_valid.append(
                torch.zeros((n_slots, self.batch, n_rays), dtype=torch.bool, device=self.device)
            )
            self._deliv_origin.append(
                torch.empty((self.batch, 3), dtype=torch.float32, device=self.device)
            )
            self._deliv_endpoints.append(
                torch.empty((self.batch, n_rays, 3), dtype=torch.float32, device=self.device)
            )
            self._deliv_hits.append(
                torch.empty((self.batch, n_rays), dtype=torch.bool, device=self.device)
            )
            self._deliv_valid.append(
                torch.empty((self.batch, n_rays), dtype=torch.bool, device=self.device)
            )
            self._slot_active.append([False] * n_slots)
            self._slot_min_tick.append([0] * n_slots)
            self._slot_max_tick.append([0] * n_slots)

        self._win_slot_buf: torch.Tensor = torch.zeros(
            (self.batch,), dtype=torch.int32, device=self.device
        )
        self._write_ptr: list[int] = [0, 0]
        self._next_scan: list[float] = [0.0, 0.0]
        self._tick: int = 0
        self._last_tick: int = -1
        self._sample_dr_params(None)

    def _sample_dr_params(self, mask: torch.Tensor | None) -> None:
        if not self.degradation:
            if mask is None:
                self.pos_bias.zero_()
                self.angle_bias.zero_()
                self.delay_ticks.zero_()
            return

        dev = self.device
        gen = self.gen
        new_pos = (
            2.0 * torch.rand((2, self.batch, 3), device=dev, dtype=torch.float32, generator=gen)
            - 1.0
        ) * float(self.config.mount_pos_bias_m)
        new_ang = (
            2.0 * torch.rand((2, self.batch, 3), device=dev, dtype=torch.float32, generator=gen)
            - 1.0
        ) * self._angle_bias_scale

        (lo0, hi0), (lo1, hi1) = self._delay_ranges_s
        d0 = lo0 + (hi0 - lo0) * torch.rand(
            (self.batch,), device=dev, dtype=torch.float32, generator=gen
        )
        d1 = lo1 + (hi1 - lo1) * torch.rand(
            (self.batch,), device=dev, dtype=torch.float32, generator=gen
        )
        new_del = torch.round(torch.stack((d0, d1), dim=1) / self.dt).to(torch.int64)

        if mask is None:
            self.pos_bias = new_pos
            self.angle_bias = new_ang
            self.delay_ticks = new_del
        else:
            m = mask.to(device=dev, dtype=torch.bool)
            m_3 = m.reshape(1, self.batch, 1)
            m_2 = m.reshape(self.batch, 1)
            self.pos_bias = torch.where(m_3, new_pos, self.pos_bias)
            self.angle_bias = torch.where(m_3, new_ang, self.angle_bias)
            self.delay_ticks = torch.where(m_2, new_del, self.delay_ticks)

    def reset(self, mask: torch.Tensor | None = None, seed: int | None = None) -> None:
        """Reset grid, ring buffers, and DR parameters for all or boolean-masked envs."""
        if seed is not None:
            self.seed = int(seed)
            self.gen.manual_seed(self.seed)

        self.grid.reset(mask)
        if mask is None:
            for idx, n_slots in enumerate(self._ring_slots):
                self._ring_pending[idx].zero_()
                for s in range(n_slots):
                    self._slot_active[idx][s] = False
                    self._slot_min_tick[idx][s] = 0
                    self._slot_max_tick[idx][s] = 0
            self._write_ptr = [0, 0]
            self._next_scan = [0.0, 0.0]
            self._tick = 0
            self._last_tick = -1
            self._sample_dr_params(None)
            return

        m = mask.to(device=self.device, dtype=torch.bool)
        for idx in range(len(self._ring_slots)):
            self._ring_pending[idx].masked_fill_(m.unsqueeze(0), False)
        self._sample_dr_params(m)

    def _degrade_torch(
        self,
        index: int,
        distance: torch.Tensor,
        ids: torch.Tensor,
        columns: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_min, r_max = self.ranges[index]
        valid = distance >= r_min
        hit = ids != -1
        if not self.config.enabled:
            return distance, valid, hit

        dev = self.device
        gen = self.gen
        if index == 0:
            sigma = (
                float(self.config.d435_noise_c0_m)
                + float(self.config.d435_noise_c2_m) * distance.square()
            )
            noise = (
                torch.randn(distance.shape, device=dev, dtype=distance.dtype, generator=gen) * sigma
            )

            w, h = self._d435_wh
            image = distance.reshape(self.batch, h, w)
            edge = torch.zeros_like(image, dtype=torch.bool)
            edge[:, :, 1:] |= (image[:, :, 1:] - image[:, :, :-1]).abs() > 0.25
            edge[:, 1:, :] |= (image[:, 1:, :] - image[:, :-1, :]).abs() > 0.25
            u_fly = torch.rand(distance.shape, device=dev, dtype=torch.float32, generator=gen)
            fly = edge.reshape(distance.shape) & (u_fly < float(self.config.d435_edge_fly_prob))
            amp = float(self.config.d435_edge_fly_amp_m)
            fly_delta = (
                2.0 * torch.rand(distance.shape, device=dev, dtype=torch.float32, generator=gen)
                - 1.0
            ) * amp
            noise = noise + torch.where(fly, fly_delta, 0.0)

            hole_lo, hole_hi = self.config.d435_hole_frac_range
            hole_prob = hole_lo + (hole_hi - hole_lo) * torch.rand(
                (self.batch, 1, 1), device=dev, dtype=torch.float32, generator=gen
            )
            coarse = (
                torch.rand(
                    (self.batch, h // 3, w // 3), device=dev, dtype=torch.float32, generator=gen
                )
                < hole_prob
            )
            holes = (
                coarse.repeat_interleave(3, dim=1)
                .repeat_interleave(3, dim=2)
                .reshape(distance.shape)
            )
            valid = valid & (~holes)
        else:
            noise = (
                torch.randn(distance.shape, device=dev, dtype=distance.dtype, generator=gen)
                * float(self.config.mid360_noise_std_m)
            )
            drop_lo, drop_hi = self.config.mid360_drop_frac_range
            drop_prob = drop_lo + (drop_hi - drop_lo) * torch.rand(
                (self.batch, 1), device=dev, dtype=torch.float32, generator=gen
            )
            valid = valid & (
                torch.rand(distance.shape, device=dev, dtype=torch.float32, generator=gen)
                >= drop_prob
            )
            radii = columns[..., 2].gather(1, ids.clamp_min(0))
            thin_miss = (
                (ids >= 0)
                & (radii < float(self.config.mid360_thin_pillar_radius_m))
                & (
                    torch.rand(distance.shape, device=dev, dtype=torch.float32, generator=gen)
                    < float(self.config.mid360_thin_pillar_miss_prob)
                )
            )
            valid = valid & (~thin_miss)

        degraded = torch.where(hit, (distance + noise).clamp(r_min, r_max), distance)
        return degraded, valid, hit

    def _deliver_slot(
        self,
        index: int,
        slot: int,
        cur_tick: int,
        stance_pos: torch.Tensor,
        c_yaw: torch.Tensor,
        s_yaw: torch.Tensor,
    ) -> None:
        if not self._slot_active[index][slot] or cur_tick < self._slot_min_tick[index][slot]:
            return
        ready = self._ring_pending[index][slot] & (self._ring_deliver[index][slot] <= cur_tick)
        self._ring_pending[index][slot].masked_fill_(ready, False)
        if cur_tick >= self._slot_max_tick[index][slot]:
            self._slot_active[index][slot] = False

        if self._use_triton and self.batch > 0:
            n_rays = int(self.rays[index].shape[0])
            block_r = 128
            with torch.cuda.device(self.device):
                _gather_ring_to_stance_td_kernel[(self.batch, triton.cdiv(n_rays, block_r))](
                    self._ring_origin[index],
                    self._ring_endpoints[index],
                    self._ring_hits[index].view(torch.uint8),
                    self._ring_valid[index].view(torch.uint8),
                    self._win_slot_buf,
                    ready.contiguous().view(torch.uint8),
                    stance_pos,
                    c_yaw,
                    s_yaw,
                    self._deliv_origin[index],
                    self._deliv_endpoints[index],
                    self._deliv_hits[index].view(torch.uint8),
                    self._deliv_valid[index].view(torch.uint8),
                    self.batch,
                    n_rays,
                    slot,
                    BLOCK_R=block_r,
                )
            self.grid.integrate_scan_torch(
                self._deliv_origin[index],
                self._deliv_endpoints[index],
                self._deliv_hits[index],
                self._deliv_valid[index],
                sensor=self.names[index],
                active_mask=ready,
            )
            return

        origins_td, endpoints_td = _world_to_stance_td(
            self._ring_origin[index][slot],
            self._ring_endpoints[index][slot],
            stance_pos,
            c_yaw,
            s_yaw,
        )
        self.grid.integrate_scan_torch(
            origins_td,
            endpoints_td,
            self._ring_hits[index][slot],
            self._ring_valid[index][slot],
            sensor=self.names[index],
            active_mask=ready,
        )

    def _deliver_due_slots(
        self,
        index: int,
        cur_tick: int,
        consecutive_tick: bool,
        stance_pos: torch.Tensor,
        c_yaw: torch.Tensor,
        s_yaw: torch.Tensor,
    ) -> None:
        """Deliver buffered scans due at ``cur_tick`` with zero sync, merging disjoint slots."""
        n_slots = self._ring_slots[index]
        base = self._write_ptr[index]
        due = [
            (base + offset) % n_slots
            for offset in range(n_slots)
            if self._slot_active[index][(base + offset) % n_slots]
            and cur_tick >= self._slot_min_tick[index][(base + offset) % n_slots]
        ]
        if not due:
            return
        if len(due) == 1 or not consecutive_tick:
            for slot in due:
                self._deliver_slot(index, slot, cur_tick, stance_pos, c_yaw, s_yaw)
            return

        # On consecutive ticks, at most one slot per sensor can be ready for any env b
        # (distinct capture ticks + constant per-env delay). Merge into a single GPU fusion call.
        s0 = due[0]
        r0 = self._ring_pending[index][s0] & (self._ring_deliver[index][s0] <= cur_tick)
        self._ring_pending[index][s0].masked_fill_(r0, False)
        if cur_tick >= self._slot_max_tick[index][s0]:
            self._slot_active[index][s0] = False

        if self._use_triton and self.batch > 0:
            merged_ready = r0
            win_slot = self._win_slot_buf
            win_slot.fill_(s0)
            for slot in due[1:]:
                rk = self._ring_pending[index][slot] & (
                    self._ring_deliver[index][slot] <= cur_tick
                )
                self._ring_pending[index][slot].masked_fill_(rk, False)
                if cur_tick >= self._slot_max_tick[index][slot]:
                    self._slot_active[index][slot] = False
                win_slot.masked_fill_(rk, slot)
                merged_ready = merged_ready | rk

            n_rays = int(self.rays[index].shape[0])
            block_r = 128
            with torch.cuda.device(self.device):
                _gather_ring_to_stance_td_kernel[(self.batch, triton.cdiv(n_rays, block_r))](
                    self._ring_origin[index],
                    self._ring_endpoints[index],
                    self._ring_hits[index].view(torch.uint8),
                    self._ring_valid[index].view(torch.uint8),
                    win_slot,
                    merged_ready.contiguous().view(torch.uint8),
                    stance_pos,
                    c_yaw,
                    s_yaw,
                    self._deliv_origin[index],
                    self._deliv_endpoints[index],
                    self._deliv_hits[index].view(torch.uint8),
                    self._deliv_valid[index].view(torch.uint8),
                    self.batch,
                    n_rays,
                    -1,
                    BLOCK_R=block_r,
                )
            self.grid.integrate_scan_torch(
                self._deliv_origin[index],
                self._deliv_endpoints[index],
                self._deliv_hits[index],
                self._deliv_valid[index],
                sensor=self.names[index],
                active_mask=merged_ready,
            )
            return

        merged_ready = r0
        merged_origin = self._ring_origin[index][s0]
        merged_endpoints = self._ring_endpoints[index][s0]
        merged_hits = self._ring_hits[index][s0]
        merged_valid = self._ring_valid[index][s0]

        for slot in due[1:]:
            rk = self._ring_pending[index][slot] & (self._ring_deliver[index][slot] <= cur_tick)
            self._ring_pending[index][slot].masked_fill_(rk, False)
            if cur_tick >= self._slot_max_tick[index][slot]:
                self._slot_active[index][slot] = False
            rk2 = rk.unsqueeze(-1)
            rk3 = rk2.unsqueeze(-1)
            merged_origin = torch.where(rk2, self._ring_origin[index][slot], merged_origin)
            merged_endpoints = torch.where(rk3, self._ring_endpoints[index][slot], merged_endpoints)
            merged_hits = torch.where(rk2, self._ring_hits[index][slot], merged_hits)
            merged_valid = torch.where(rk2, self._ring_valid[index][slot], merged_valid)
            merged_ready = merged_ready | rk

        origins_td, endpoints_td = _world_to_stance_td(
            merged_origin,
            merged_endpoints,
            stance_pos,
            c_yaw,
            s_yaw,
        )
        self.grid.integrate_scan_torch(
            origins_td,
            endpoints_td,
            merged_hits,
            merged_valid,
            sensor=self.names[index],
            active_mask=merged_ready,
        )

    def update(
        self,
        columns: torch.Tensor,
        t: float,
        dt: float,
        torso_true: tuple[torch.Tensor, torch.Tensor],
        torso_odom: tuple[torch.Tensor, torch.Tensor],
        stance_pos: torch.Tensor,
        stance_yaw: torch.Tensor,
        deltas_xy: torch.Tensor | None = None,
        deltas_yaw: torch.Tensor | None = None,
        switched_mask: torch.Tensor | None = None,
        tick: int | None = None,
    ) -> None:
        """Advance grid memory, raycast due sensors, and fuse due ring-buffered scans on GPU."""
        cur_tick = self._tick if tick is None else int(tick)
        consecutive_tick = cur_tick == self._last_tick + 1
        self._last_tick = cur_tick
        self._tick = cur_tick + 1

        if switched_mask is not None and deltas_xy is not None and deltas_yaw is not None:
            self.grid.roll_on_stance_switch_torch(deltas_xy, deltas_yaw, switched_mask)
        self.grid.decay(dt)

        cols = columns.to(device=self.device, dtype=torch.float32).contiguous()
        phys_pos = torso_true[0].to(device=self.device, dtype=torch.float32)
        phys_rot_torso = torso_true[1].to(device=self.device, dtype=torch.float32)
        odom_pos = torso_odom[0].to(device=self.device, dtype=torch.float32)
        odom_rot_torso = torso_odom[1].to(device=self.device, dtype=torch.float32)
        s_pos = stance_pos.to(device=self.device, dtype=torch.float32).contiguous()
        s_yaw_t = stance_yaw.to(device=self.device, dtype=torch.float32)
        c_yaw = torch.cos(s_yaw_t).contiguous()
        s_yaw = torch.sin(s_yaw_t).contiguous()
        n_cols = int(cols.shape[1])

        for index, (name, rays) in enumerate(zip(self.names, self.rays, strict=True)):
            # 1. Deliver previously buffered scans due on cur_tick in oldest-first FIFO order.
            if self.degradation:
                self._deliver_due_slots(index, cur_tick, consecutive_tick, s_pos, c_yaw, s_yaw)

            # 2. Fire new scan when sensor cadence is reached.
            if t + 1e-6 >= self._next_scan[index]:
                self._next_scan[index] += 1.0 / self.hz[index]

                if self.config.enabled:
                    vib_rad = math.radians(self.config.frame_vib_deg)
                    angles = self.angle_bias[index] + (
                        2.0
                        * torch.rand(
                            self.angle_bias[index].shape,
                            device=self.device,
                            dtype=torch.float32,
                            generator=self.gen,
                        )
                        - 1.0
                    ) * vib_rad
                    bias_rot = _rpy_extrinsic_xyz_to_mat_torch(angles)
                    phys_rot = torch.matmul(
                        torch.matmul(phys_rot_torso, self.orient[index]), bias_rot
                    ).contiguous()
                    mount_phys = self.mount[index].unsqueeze(0) + self.pos_bias[index]
                    phys_origin = (
                        phys_pos + torch.bmm(phys_rot_torso, mount_phys.unsqueeze(-1)).squeeze(-1)
                    ).contiguous()
                else:
                    phys_rot = torch.matmul(phys_rot_torso, self.orient[index]).contiguous()
                    phys_origin = (
                        phys_pos + torch.matmul(phys_rot_torso, self.mount[index])
                    ).contiguous()

                n_rays = int(rays.shape[0])
                if self._use_triton and self.batch > 0:
                    distance = torch.empty(
                        (self.batch, n_rays), device=self.device, dtype=torch.float32
                    )
                    ids = torch.empty(
                        (self.batch, n_rays), device=self.device, dtype=torch.int64
                    )
                    block_r = 128
                    with torch.cuda.device(self.device):
                        _cylinder_rays_rot_kernel[(self.batch, triton.cdiv(n_rays, block_r))](
                            phys_origin,
                            phys_rot,
                            rays,
                            cols,
                            distance,
                            ids,
                            n_rays,
                            n_cols,
                            float(self.ranges[index][1]),
                            BLOCK_R=block_r,
                        )
                else:
                    ray_dirs_phys = torch.matmul(rays.unsqueeze(0), phys_rot.transpose(-1, -2))
                    distance, ids = cylinder_rays(
                        phys_origin, ray_dirs_phys, cols, self.ranges[index][1], ray_block=512
                    )
                ranges, valid, hits = self._degrade_torch(index, distance, ids, cols)

                if (
                    not self.config.enabled
                    and odom_pos is phys_pos
                    and odom_rot_torso is phys_rot_torso
                ):
                    odom_origin = phys_origin
                    odom_rot = phys_rot
                else:
                    odom_origin = (
                        odom_pos + torch.matmul(odom_rot_torso, self.mount[index])
                    ).contiguous()
                    odom_rot = torch.matmul(odom_rot_torso, self.orient[index]).contiguous()

                if not self.degradation:
                    if self._use_triton and self.batch > 0:
                        block_r = 128
                        with torch.cuda.device(self.device):
                            _endpoints_from_ranges_kernel[
                                (self.batch, triton.cdiv(n_rays, block_r))
                            ](
                                odom_origin,
                                odom_rot,
                                rays,
                                ranges.contiguous(),
                                s_pos,
                                c_yaw,
                                s_yaw,
                                self._deliv_origin[index],
                                self._deliv_endpoints[index],
                                n_rays,
                                TO_STANCE_TD=True,
                                BLOCK_R=block_r,
                            )
                        self.grid.integrate_scan_torch(
                            self._deliv_origin[index],
                            self._deliv_endpoints[index],
                            hits,
                            valid,
                            sensor=name,
                        )
                    else:
                        ray_dirs_odom = torch.matmul(rays.unsqueeze(0), odom_rot.transpose(-1, -2))
                        endpoints_w = odom_origin.unsqueeze(1) + ray_dirs_odom * ranges.unsqueeze(-1)
                        origins_td, endpoints_td = _world_to_stance_td(
                            odom_origin, endpoints_w, s_pos, c_yaw, s_yaw
                        )
                        self.grid.integrate_scan_torch(
                            origins_td,
                            endpoints_td,
                            hits,
                            valid,
                            sensor=name,
                        )
                else:
                    slot = self._write_ptr[index]
                    torch.add(
                        self.delay_ticks[:, index], cur_tick, out=self._ring_deliver[index][slot]
                    )
                    self._ring_pending[index][slot].fill_(True)
                    self._ring_origin[index][slot].copy_(odom_origin)
                    if self._use_triton and self.batch > 0:
                        block_r = 128
                        with torch.cuda.device(self.device):
                            _endpoints_from_ranges_kernel[
                                (self.batch, triton.cdiv(n_rays, block_r))
                            ](
                                odom_origin,
                                odom_rot,
                                rays,
                                ranges.contiguous(),
                                s_pos,
                                c_yaw,
                                s_yaw,
                                self._deliv_origin[index],
                                self._ring_endpoints[index][slot],
                                n_rays,
                                TO_STANCE_TD=False,
                                BLOCK_R=block_r,
                            )
                    else:
                        ray_dirs_odom = torch.matmul(rays.unsqueeze(0), odom_rot.transpose(-1, -2))
                        endpoints_w = odom_origin.unsqueeze(1) + ray_dirs_odom * ranges.unsqueeze(-1)
                        self._ring_endpoints[index][slot].copy_(endpoints_w)
                    self._ring_hits[index][slot].copy_(hits)
                    self._ring_valid[index][slot].copy_(valid)
                    self._slot_active[index][slot] = True
                    self._slot_min_tick[index][slot] = cur_tick + self._min_delay_ticks[index]
                    self._slot_max_tick[index][slot] = cur_tick + self._max_delay_ticks[index]
                    self._write_ptr[index] = (slot + 1) % self._ring_slots[index]

                    # Support zero-tick quantized delays (e.g. if dt is coarse).
                    if self._min_delay_ticks[index] == 0:
                        self._deliver_slot(index, slot, cur_tick, s_pos, c_yaw, s_yaw)

        self.grid.update_velocity_channels_torch(
            cols,
            s_pos,
            s_yaw_t,
            dt,
            sensor_dr=self.degradation,
            generator=self.gen,
        )

    def get_local_grid(self) -> torch.Tensor:
        """Return ``(B, 6, 64, 64)`` float32 ``[occ_low, occ_body, esdf_norm, vis_conf, vx_norm, vy_norm]``."""
        return self.grid.get_local_grid()

    def get_dual_esdf_m(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(esdf_low_union_m, esdf_body_m)``, each ``(B, 64, 64)`` float32 [m]."""
        return self.grid.get_dual_esdf_m()

    def sample_dual_esdf_torch(self, xy_td: torch.Tensor, *, body: bool) -> torch.Tensor:
        """Batched bilinear ESDF lookup at ``xy_td`` ``(B, ..., 2)`` in ``F_stance_td``."""
        return self.grid.sample_dual_esdf_torch(xy_td, body=body)


class CylinderSensors:
    """Raycast on the training device and fuse delivered scans in each touchdown frame."""

    def __init__(self, batch: int, device: str, seed: int, *, degradation: bool):
        self.rng = np.random.default_rng(seed)
        self.config = SensorDegradationCfg(enabled=degradation)
        mount = G1HeadSensorMountCfg()
        rays = (
            d435_unit_rays(*mount.d435_res_wh, mount.d435_fov_h_deg, mount.d435_fov_v_deg),
            mid360_unit_rays(*mount.mid360_rings_az, *mount.mid360_sensor_el_deg),
        )
        self.names = ("d435", "mid360")
        self.rays = [torch.tensor(ray, dtype=torch.float32, device=device) for ray in rays]
        self.orient = [rpy_extrinsic_xyz_to_mat(*rpy) for rpy in (mount.d435_rpy, mount.mid360_rpy)]
        self.mount = np.asarray((mount.d435_pos, mount.mid360_pos)) + (0, 0, 0.01)
        self.hz = (mount.d435_hz, mount.mid360_hz)
        self.ranges = (mount.d435_range_m, mount.mid360_range_m)
        self.grids = [LocalEgoGridBuilder() for _ in range(batch)]
        self.pos_bias = (
            self.rng.uniform(-0.02, 0.02, (2, batch, 3)) if degradation else np.zeros((2, batch, 3))
        )
        bias = self.rng.uniform(-1.0, 1.0, (2, batch, 3)) * np.radians((2.5, 2.5, 1.5))
        self.angle_bias = bias if degradation else np.zeros_like(bias)
        self.delays = (
            self.rng.uniform((0.02, 0.04), (0.06, 0.10), (batch, 2))
            if degradation
            else np.zeros((batch, 2))
        )
        self.queues = [[deque() for _ in self.names] for _ in range(batch)]
        self.next_scan = np.zeros(2)
        self.batch = batch
        self.device = device

    def _degrade(self, index, distance, ids, columns):
        valid = distance >= self.ranges[index][0]
        hit = ids != -1
        if not self.config.enabled:
            return distance, valid, hit
        rng = self.rng
        if index == 0:
            sigma = 0.005 + 0.008 * distance**2
            noise = rng.normal(0.0, sigma)
            image = distance.reshape(self.batch, 36, 48)
            edge = np.zeros_like(image, dtype=bool)
            edge[:, :, 1:] |= np.abs(np.diff(image, axis=2)) > 0.25
            edge[:, 1:, :] |= np.abs(np.diff(image, axis=1)) > 0.25
            fly = edge.reshape(distance.shape) & (rng.random(distance.shape) < 0.20)
            noise += fly * rng.uniform(-0.15, 0.15, distance.shape)
            coarse = rng.random((self.batch, 12, 16)) < rng.uniform(0.05, 0.15, (self.batch, 1, 1))
            valid &= ~np.repeat(np.repeat(coarse, 3, axis=1), 3, axis=2).reshape(distance.shape)
        else:
            noise = rng.normal(0.0, 0.02, distance.shape)
            valid &= rng.random(distance.shape) >= rng.uniform(0.05, 0.15, (self.batch, 1))
            radii = np.take_along_axis(columns[..., 2], np.maximum(ids, 0), axis=1)
            valid &= ~((ids >= 0) & (radii < 0.04) & (rng.random(distance.shape) < 0.15))
        return np.where(hit, np.clip(distance + noise, *self.ranges[index]), distance), valid, hit

    def update(
        self,
        columns: torch.Tensor,
        t: float,
        dt: float,
        torso_true: tuple[np.ndarray, np.ndarray],
        torso_odom: tuple[np.ndarray, np.ndarray],
        stance_pos: np.ndarray,
        stance_yaw: np.ndarray,
        deltas: np.ndarray | None = None,
        switched: np.ndarray | None = None,
    ) -> None:
        physical_pos, physical_rot = torso_true
        nominal_pos, nominal_rot = torso_odom
        for index, (name, rays) in enumerate(zip(self.names, self.rays, strict=True)):
            if t + 1e-6 >= self.next_scan[index]:
                self.next_scan[index] += 1 / self.hz[index]
                noise = self.angle_bias[index]
                if self.config.enabled:
                    noise = noise + self.rng.uniform(
                        -math.radians(0.3), math.radians(0.3), noise.shape
                    )
                bias = np.stack([rpy_extrinsic_xyz_to_mat(*angles) for angles in noise])
                phys_rot = (physical_rot @ self.orient[index]) @ bias
                phys_origin = (
                    physical_pos
                    + (physical_rot @ (self.mount[index] + self.pos_bias[index])[..., None])[..., 0]
                )
                distance, ids = cylinder_rays(
                    columns.new_tensor(phys_origin),
                    rays @ columns.new_tensor(phys_rot).transpose(-1, -2),
                    columns,
                    self.ranges[index][1],
                )
                ranges, valid, hits = self._degrade(
                    index, distance.cpu().numpy(), ids.cpu().numpy(), columns.cpu().numpy()
                )
                odom_origin = nominal_pos + nominal_rot @ self.mount[index]
                odom_rotation = nominal_rot @ self.orient[index]
                directions = rays.cpu().numpy() @ odom_rotation.transpose(0, 2, 1)
                endpoints = odom_origin[:, None] + directions * ranges[..., None]
                for b in range(self.batch):
                    self.queues[b][index].append(
                        (
                            t + self.delays[b, index],
                            odom_origin[b],
                            endpoints[b, valid[b]],
                            hits[b, valid[b]],
                        )
                    )
            scan_grids, scans = [], []
            for b, grid in enumerate(self.grids):
                if index == 0:
                    if switched is not None and switched[b]:
                        grid.roll_on_stance_switch(deltas[b, :2], deltas[b, 2])
                    grid.decay(dt)
                rotation = rpy_extrinsic_xyz_to_mat(0, 0, stance_yaw[b])
                queue = self.queues[b][index]
                while queue and queue[0][0] <= t + 1e-6:
                    _, origin, points, hit = queue.popleft()
                    scan = (
                        (origin - stance_pos[b]) @ rotation,
                        (points - stance_pos[b]) @ rotation,
                        hit,
                    )
                    if self.device.startswith("cuda"):
                        scan_grids.append(grid)
                        scans.append(scan)
                    else:
                        grid.integrate_scan(*scan, sensor=name)
            fuse_grid_scans(scan_grids, scans, name, self.device)
        for grid in self.grids:
            grid.extract_dynamic_obstacle_tubes(t_now=float(t))
