"""Cylinder curriculum shared by analytic sensing, demonstrations and mjlab."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
import torch

from supermimic.kinematics.ego_sensor_geometry import mid360_unit_rays

LAYOUTS = (
    "sparse_slalom",
    "narrow_gates",
    "dense_poisson_forest",
    "pillar_wall_corridor",
    "mixed_height_dynamic",
    "walled_box_corridor",
)
N_CYLINDERS = 40
FIELD_MIN = np.array((0.0, -4.0))
FIELD_MAX = np.array((16.0, 4.0))
START_XY = np.array((1.0, 0.0))
GOAL_XY = np.array((14.5, 0.0))


@dataclass(frozen=True)
class Mid360LidarPatternCfg:
    """mjlab ray pattern in sensor coordinates. The mount supplies the inverted roll."""

    rings: int = 12
    azimuths: int = 90
    elevation_deg: tuple[float, float] = (-7.0, 52.0)

    def generate_rays(self, mj_model, device: str):
        del mj_model
        directions = torch.tensor(
            mid360_unit_rays(self.rings, self.azimuths, *self.elevation_deg),
            device=device,
            dtype=torch.float32,
        )
        return torch.zeros_like(directions), directions


def corridor_path(
    columns: np.ndarray, start: np.ndarray, goal: np.ndarray, *, resolution: float = 0.20
) -> np.ndarray | None:
    """Find a cylinder-clear centerline, inflating every column by half the minimum corridor width."""
    start, goal = np.asarray(start), np.asarray(goal)
    x, y = np.meshgrid(
        np.arange(FIELD_MIN[0], FIELD_MAX[0] + 1e-6, resolution),
        np.arange(FIELD_MIN[1], FIELD_MAX[1] + 1e-6, resolution),
        indexing="ij",
    )
    active = columns[columns[:, 2] > 0]
    # Include half a cell for the motion between adjacent centers.
    delta = np.stack((x, y), axis=-1)[..., None, :] - active[:, :2]
    blocked = (np.linalg.norm(delta, axis=-1) < active[:, 2] + 0.44 + resolution / 2).any(axis=-1)
    src, dst = (tuple(np.rint((p - FIELD_MIN) / resolution).astype(int)) for p in (start, goal))
    if blocked[src] or blocked[dst]:
        return None
    costs = {src: 0.0}
    prev = {}
    queue = [(math.dist(src, dst), 0.0, src)]
    while queue:
        _, cost, node = heapq.heappop(queue)
        if cost != costs[node]:
            continue
        if node == dst:
            points = [dst]
            while points[-1] != src:
                points.append(prev[points[-1]])
            path = FIELD_MIN + resolution * np.asarray(points[::-1])
            return np.concatenate((start[None], path[1:-1], goal[None]))
        for dx, dy in ((1, 0), (1, 1), (1, -1), (0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1)):
            nxt = node[0] + dx, node[1] + dy
            ix, iy = nxt
            if not (0 <= ix < blocked.shape[0] and 0 <= iy < blocked.shape[1]) or blocked[nxt]:
                continue
            if dx and dy and (blocked[node[0], iy] or blocked[ix, node[1]]):
                continue
            score = cost + math.hypot(dx, dy)
            if score < costs.get(nxt, math.inf):
                costs[nxt], prev[nxt] = score, node
                heapq.heappush(queue, (score + math.dist(nxt, dst), score, nxt))
    return None


def _sample_polyline_points(vertices: tuple[np.ndarray, ...], count: int) -> np.ndarray:
    """Sample ``count`` evenly spaced points by arc length along a 2D polyline."""
    pts = np.asarray(vertices, dtype=np.float64)
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    cum = np.concatenate(([0.0], np.cumsum(segs)))
    total = float(cum[-1])
    if count <= 1 or total <= 1e-9:
        return np.repeat(pts[:1], max(count, 1), axis=0)
    out = np.empty((count, 2), dtype=np.float64)
    for i, s in enumerate(np.linspace(0.0, total, count)):
        idx = min(int(np.searchsorted(cum, s, side="right")) - 1, len(segs) - 1)
        idx = max(idx, 0)
        seg_len = max(float(segs[idx]), 1e-9)
        alpha = float(np.clip((s - cum[idx]) / seg_len, 0.0, 1.0))
        out[i] = (1.0 - alpha) * pts[idx] + alpha * pts[idx + 1]
    return out


def _walled_box_corridor(
    rng: np.random.Generator, density: float, *, fallback: bool
) -> tuple[list[tuple[float, ...]], tuple[float, float]]:
    """Generate a continuous two-sided straight+dogleg walled corridor with interior boxes."""
    rows: list[tuple[float, ...]] = []
    bend_sign = -1.0 if rng.random() < 0.5 else 1.0

    if fallback:
        inner_w = 2.15
        r_w = 0.14
        wall_h = 1.60
        spacing = 0.32
        n_side = 14
        bend_rad = bend_sign * math.radians(15.0)
        total_len = (n_side - 1) * spacing
        seg1_len = 0.42 * total_len
        seg2_len = 0.34 * total_len
        seg3_len = total_len - seg1_len - seg2_len
        x_bend = 4.65
    else:
        inner_w = float(rng.uniform(1.70, 2.10))
        r_w = float(rng.uniform(0.12, 0.16))
        wall_h = float(rng.uniform(1.50, 1.70))
        spacing = float(rng.uniform(0.26, 0.34))
        if spacing < 0.29:
            n_side = 15
        elif spacing < 0.32:
            n_side = int(rng.integers(14, 16))
        else:
            n_side = int(rng.integers(13, 16))
        bend_rad = bend_sign * math.radians(float(rng.uniform(15.0, 28.0)))
        total_len = (n_side - 1) * spacing
        seg1_frac = float(rng.uniform(0.40, 0.46))
        seg2_frac = float(rng.uniform(0.30, 0.36))
        seg1_len = seg1_frac * total_len
        seg2_len = seg2_frac * total_len
        seg3_len = total_len - seg1_len - seg2_len
        x_bend_lo = max(4.50, 2.35 + seg1_len)
        x_bend_hi = max(x_bend_lo + 0.05, min(5.85, 3.35 + seg1_len))
        x_bend = float(rng.uniform(x_bend_lo, x_bend_hi))

    x_start = x_bend - seg1_len
    cos_b, sin_b = math.cos(bend_rad), math.sin(bend_rad)
    p0 = np.array((x_start, 0.0), dtype=np.float64)
    p1 = np.array((x_bend, 0.0), dtype=np.float64)
    p2 = p1 + seg2_len * np.array((cos_b, sin_b), dtype=np.float64)
    p3 = p2 + np.array((seg3_len, 0.0), dtype=np.float64)

    wall_offset = 0.5 * inner_w + r_w
    miter_dx = wall_offset * math.tan(0.5 * bend_rad)
    for side in (-1.0, 1.0):
        w0 = p0 + np.array((0.0, side * wall_offset))
        w1 = p1 + np.array((-side * miter_dx, side * wall_offset))
        w2 = p2 + np.array((-side * miter_dx, side * wall_offset))
        w3 = p3 + np.array((0.0, side * wall_offset))
        for wx, wy in _sample_polyline_points((w0, w1, w2, w3), n_side):
            rows.append((float(wx), float(wy), r_w, wall_h, 0.0, 0.0))

    def corridor_frame(s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if s <= seg1_len:
            return (
                p0 + np.array((s, 0.0)),
                np.array((1.0, 0.0)),
                np.array((0.0, 1.0)),
                0,
            )
        if s <= seg1_len + seg2_len:
            ds = s - seg1_len
            return (
                p1 + ds * np.array((cos_b, sin_b)),
                np.array((cos_b, sin_b)),
                np.array((-sin_b, cos_b)),
                1,
            )
        ds = s - seg1_len - seg2_len
        return (
            p2 + np.array((ds, 0.0)),
            np.array((1.0, 0.0)),
            np.array((0.0, 1.0)),
            2,
        )

    def add_box(
        s_pos: float,
        side: float,
        height: float,
        *,
        allow_pair: bool,
        tight_to_wall: bool = False,
        prior_boxes: list[tuple[float, float, float]],
    ) -> None:
        center, tangent, normal, seg_idx = corridor_frame(s_pos)
        min_gap = 1.40 if seg_idx == 1 else 1.35
        r_hi = min(0.23, max(0.165, 0.5 * (inner_w + 0.04 - min_gap)))
        r_box = 0.17 if fallback else float(rng.uniform(0.16, r_hi))
        lat_hi = max(0.22, 0.5 * inner_w - r_box + 0.04)
        lat_lo = max(0.22, min_gap + r_box - 0.5 * inner_w)
        if tight_to_wall:
            lat_lo = max(lat_lo, lat_hi - 0.10)
        lat_lo = min(lat_lo, lat_hi)
        lat = 0.72 if fallback else float(rng.uniform(lat_lo, lat_hi))
        base_xy = center + (side * lat) * normal

        # Keep tight-pair cylinders strictly inside their segment and clear of prior boxes
        seg_start = (0.0, seg1_len, seg1_len + seg2_len)[seg_idx]
        seg_end = (seg1_len, seg1_len + seg2_len, total_len)[seg_idx]
        half_pair = 0.62 * r_box

        def clear_of_prior(xy_pt: np.ndarray) -> bool:
            return all(
                math.hypot(float(xy_pt[0]) - bx, float(xy_pt[1]) - by) - r_box - br >= 1.42
                for bx, by, br in prior_boxes
            )

        can_pair = (
            allow_pair
            and not fallback
            and len(rows) + 2 <= N_CYLINDERS
            and (s_pos - half_pair) > (seg_start + 0.15)
            and (s_pos + half_pair) < (seg_end - 0.15)
            and rng.random() < 0.50
            and clear_of_prior(base_xy - half_pair * tangent)
            and clear_of_prior(base_xy + half_pair * tangent)
        )
        offsets = (-half_pair, half_pair) if can_pair else (0.0,)
        placed: list[tuple[float, float, float]] = []
        for off in offsets:
            if len(rows) >= N_CYLINDERS:
                break
            xy = base_xy + off * tangent
            if math.hypot(float(xy[0] - START_XY[0]), float(xy[1] - START_XY[1])) - r_box < 1.22:
                continue
            rows.append((float(xy[0]), float(xy[1]), r_box, height, 0.0, 0.0))
            placed.append((float(xy[0]), float(xy[1]), r_box))
        prior_boxes.extend(placed)

    prior_boxes: list[tuple[float, float, float]] = []
    if fallback:
        add_box(0.40 * seg1_len, -bend_sign, 0.16, allow_pair=False, prior_boxes=prior_boxes)
        add_box(
            seg1_len + seg2_len + 0.50 * seg3_len,
            bend_sign,
            1.20,
            allow_pair=False,
            prior_boxes=prior_boxes,
        )
    else:
        if total_len >= 4.25 and density >= 0.25:
            n_boxes = int(rng.choice((2, 3, 4), p=(0.20, 0.50, 0.30)))
        elif total_len >= 4.20:
            n_boxes = int(rng.choice((2, 3, 4), p=(0.30, 0.50, 0.20)))
        else:
            n_boxes = int(rng.choice((2, 3), p=(0.45, 0.55)))

        def low_h() -> float:
            return float(rng.uniform(0.13, 0.19))

        def tall_h() -> float:
            return float(rng.uniform(1.05, 1.35))

        if n_boxes == 2:
            # 1 low step-box + 1 post-corner occluded tall box on alternating sides
            s_low = float(rng.uniform(0.25, 0.55) * seg1_len)
            if rng.random() < 0.5:
                s_tall = seg1_len + float(rng.uniform(0.45, 0.72) * seg2_len)
            else:
                s_tall = seg1_len + seg2_len + float(rng.uniform(0.35, 0.68) * seg3_len)
            add_box(s_low, -bend_sign, low_h(), allow_pair=True, prior_boxes=prior_boxes)
            add_box(s_tall, bend_sign, tall_h(), allow_pair=True, prior_boxes=prior_boxes)
        elif n_boxes == 3:
            side0 = bend_sign if rng.random() < 0.70 else -bend_sign
            s0 = float(rng.uniform(0.15, 0.30) * seg1_len)
            s1 = seg1_len + float(rng.uniform(0.16, 0.34) * seg2_len)
            s2 = seg1_len + seg2_len + float(rng.uniform(0.55, 0.85) * seg3_len)
            if rng.random() < 0.70:
                # Match ego_wall_box_gen: tall Seg-1 box -> low step-box in bend -> post-corner tall box
                h0, h1, h2 = tall_h(), low_h(), tall_h()
            else:
                # Variant: low step-box in Seg-1 -> post-corner tall box in bend -> tall in Seg-3
                h0, h1, h2 = low_h(), tall_h(), tall_h()
            add_box(s0, side0, h0, allow_pair=True, prior_boxes=prior_boxes)
            add_box(s1, -side0, h1, allow_pair=True, prior_boxes=prior_boxes)
            add_box(s2, side0, h2, allow_pair=True, prior_boxes=prior_boxes)
        else:
            side0 = bend_sign if rng.random() < 0.50 else -bend_sign
            s_pts = np.linspace(0.22, total_len - 0.14, 4)
            s0 = float(s_pts[0] + rng.uniform(-0.04, 0.04))
            s1 = float(s_pts[1] + rng.uniform(-0.05, 0.05))
            s2 = float(s_pts[2] + rng.uniform(-0.05, 0.05))
            s3 = float(s_pts[3] + rng.uniform(-0.04, 0.04))
            add_box(
                s0, side0, tall_h(), allow_pair=False, tight_to_wall=True, prior_boxes=prior_boxes
            )
            add_box(
                s1, -side0, low_h(), allow_pair=False, tight_to_wall=True, prior_boxes=prior_boxes
            )
            add_box(
                s2, side0, tall_h(), allow_pair=False, tight_to_wall=True, prior_boxes=prior_boxes
            )
            add_box(
                s3,
                -side0,
                low_h() if rng.random() < 0.35 else tall_h(),
                allow_pair=False,
                tight_to_wall=True,
                prior_boxes=prior_boxes,
            )

    wall_outer_hw = 0.5 * inner_w + 2.0 * r_w
    y_band = (
        min(0.0, float(p2[1])) - wall_outer_hw - 0.85,
        max(0.0, float(p2[1])) + wall_outer_hw + 0.85,
    )
    return rows, y_band


def _layout(rng: np.random.Generator, family: str, density: float, *, fallback: bool) -> np.ndarray:
    rows: list[tuple[float, ...]] = []
    count = int(np.clip(round(128 * density), 6, 40))
    walled_y_band: tuple[float, float] | None = None

    def add(x, y, radius, height=1.7, vx=0.0, vy=0.0):
        rows.append((x, y, radius, height, vx, vy))

    if family == "sparse_slalom":
        for i, x in enumerate(np.linspace(2.4, 13.0, 7)):
            add(
                x,
                (-1) ** i * (0.78 if fallback else rng.uniform(0.25, 0.85)),
                rng.uniform(0.16, 0.30),
            )
    elif family == "narrow_gates":
        for x in (2.8, 5.5, 8.1, 11.3):
            r = rng.uniform(0.16, 0.28)
            gap = 1.25 if fallback else rng.uniform(0.90, 1.20)
            center = 0.0 if fallback else rng.uniform(-0.45, 0.45)
            for side in (-1, 1):
                add(x, center + side * (r + gap / 2), r)
    elif family == "pillar_wall_corridor":
        wall_starts = (2.7, 6.0, 9.2)
        for k, x in enumerate(wall_starts):
            spacing = rng.uniform(0.35, 0.48)
            for j in range(rng.integers(3, 7)):
                add(x + j * spacing, (-1) ** k * rng.uniform(0.95, 1.05), 0.19)
        if not fallback and rng.random() < 0.70:
            n_boxes = int(rng.integers(1, 3))
            chosen_segs = (0, 1) if n_boxes == 2 else (int(rng.integers(0, 2)),)
            box_heights = (
                [float(rng.uniform(1.05, 1.35)), float(rng.uniform(0.13, 0.19))]
                if n_boxes == 2
                else [
                    float(
                        rng.uniform(0.13, 0.19)
                        if rng.random() < 0.50
                        else rng.uniform(1.05, 1.35)
                    )
                ]
            )
            if n_boxes == 2 and rng.random() < 0.50:
                box_heights.reverse()
            for seg_k, h_box in zip(chosen_segs, box_heights, strict=True):
                r_box = float(rng.uniform(0.16, 0.22))
                bx = float(wall_starts[seg_k] + rng.uniform(0.65, 1.75))
                by = float((-1) ** seg_k * rng.uniform(0.30, 0.48))
                is_pair = len(rows) + 2 <= N_CYLINDERS and rng.random() < 0.40
                offsets = (-0.60 * r_box, 0.60 * r_box) if is_pair else (0.0,)
                existing_rows = tuple(rows)
                for off in offsets:
                    if len(rows) >= N_CYLINDERS:
                        break
                    cx = bx + off
                    if math.hypot(cx - START_XY[0], by - START_XY[1]) - r_box < 1.25:
                        continue
                    if any(
                        math.hypot(cx - a, by - b) < r_box + rr + 0.04
                        for a, b, rr, *_ in existing_rows
                    ):
                        continue
                    add(cx, by, r_box, h_box)
    elif family == "walled_box_corridor":
        walled_rows, walled_y_band = _walled_box_corridor(rng, density, fallback=fallback)
        rows.extend(walled_rows)

    for _ in range(180):
        if len(rows) >= count:
            break
        x, y = rng.uniform((2.25, -3.65), (13.3, 3.65))
        if walled_y_band is not None and walled_y_band[0] <= y <= walled_y_band[1]:
            continue
        if (
            fallback or family in ("sparse_slalom", "narrow_gates", "pillar_wall_corridor")
        ) and abs(y) < 1.55:
            continue
        r = rng.uniform(0.025 if family == "mixed_height_dynamic" else 0.12, 0.27)
        spacing = 0.15 if family == "mixed_height_dynamic" else 0.05
        if any(math.hypot(x - a, y - b) < r + rr + spacing for a, b, rr, *_ in rows):
            continue
        i = len(rows)
        if family == "mixed_height_dynamic" and i % 3 == 0:
            add(x, y, r, rng.uniform(0.12, 0.19))
        elif family == "mixed_height_dynamic" and i % 3 == 1:
            speed, angle = rng.uniform(0.15, 0.70), rng.uniform(-math.pi, math.pi)
            add(x, y, r, 1.7, speed * math.cos(angle), speed * math.sin(angle))
        else:
            add(x, y, r)
    result = np.zeros((N_CYLINDERS, 6), dtype=np.float32)
    result[: len(rows)] = rows[:N_CYLINDERS]
    return result


def _path_inside_walled_corridor(columns: np.ndarray, path: np.ndarray) -> bool:
    """Confirm the validated corridor path traverses between the two continuous walls."""
    non_wall = columns[:, 3] < 1.49
    wall_end = int(np.argmax(non_wall)) if np.any(non_wall) else 0
    if wall_end < 4:
        return True
    walls = columns[:wall_end]
    x_lo, x_hi = float(walls[:, 0].min()), float(walls[:, 0].max())
    for frac in (0.25, 0.50, 0.75):
        x_probe = x_lo + frac * (x_hi - x_lo)
        near = walls[np.abs(walls[:, 0] - x_probe) < 0.65]
        if len(near) < 2:
            continue
        p_near = path[np.argmin(np.abs(path[:, 0] - x_probe))]
        if not (float(near[:, 1].min()) < float(p_near[1]) < float(near[:, 1].max())):
            return False
    return True


def cylinder_layout(seed: int, family: str, density: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
    if family not in LAYOUTS or not 0.05 <= density <= 0.45:
        raise ValueError("Invalid cylinder curriculum family or density")
    rng = np.random.default_rng(seed)
    for fallback in (False, True):
        for _ in range(10 if not fallback else 1):
            columns = _layout(rng, family, density, fallback=fallback)
            active = columns[:, 2] > 0
            if any(
                np.any(
                    np.linalg.norm(columns[active, :2] - center, axis=-1) - columns[active, 2]
                    < radius
                )
                for center, radius in ((START_XY, 1.20), (GOAL_XY, 1.0))
            ):
                continue
            path = corridor_path(columns, START_XY, GOAL_XY)
            if path is not None:
                if family == "walled_box_corridor" and not _path_inside_walled_corridor(
                    columns, path
                ):
                    continue
                return columns, path
    raise RuntimeError(f"Validated fallback unavailable for {family}")


def advance_cylinders(columns: torch.Tensor, dt: float) -> None:
    """Move slots in-place with boundary reflection and clearance from static columns."""
    xy, radius, vel = columns[..., :2], columns[..., 2], columns[..., 4:6]
    moving = vel.square().sum(-1) > 0
    proposed = xy + vel * dt
    low = columns.new_tensor((2.40, -3.85)) + radius.unsqueeze(-1)
    high = columns.new_tensor((13.30, 3.85)) - radius.unsqueeze(-1)
    reflect = ((proposed < low) | (proposed > high)) & moving.unsqueeze(-1)
    vel.copy_(torch.where(reflect, -vel, vel))
    proposed = xy + vel * dt

    offset = proposed.unsqueeze(-2) - xy.unsqueeze(-3)
    distances = offset.norm(dim=-1)
    separation = radius.unsqueeze(-1) + radius.unsqueeze(-2) + 0.15
    static = (radius > 0) & ~moving
    blocked = (distances < separation) & static.unsqueeze(-2) & moving.unsqueeze(-1)
    nearest = distances.masked_fill(~blocked, torch.inf).argmin(dim=-1)
    normal = offset.gather(-2, nearest[..., None, None].expand(*nearest.shape, 1, 2)).squeeze(-2)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    incoming = (vel * normal).sum(dim=-1, keepdim=True).clamp_max(0.0)
    vel.sub_(2 * incoming * normal * blocked.any(dim=-1, keepdim=True))
    xy.copy_(torch.where((moving & ~blocked.any(dim=-1)).unsqueeze(-1), proposed, xy))


def cylinder_rays(
    origin: torch.Tensor,
    rays: torch.Tensor,
    columns: torch.Tensor,
    max_range: float,
    *,
    ray_block: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest finite cylinder/ground intersection for batched unit rays on the input device."""
    all_dist, all_ids = [], []
    cx = origin[:, None, :2] - columns[..., :2]
    r = columns[..., 2]
    h = columns[..., 3]
    oz = origin[:, None, 2:3]
    for ray in rays.split(ray_block, dim=1):
        dxy, dz = ray[..., :2], ray[..., 2:3]
        a = dxy.square().sum(-1, keepdim=True).clamp_min(1e-9)
        b = torch.bmm(dxy, cx.transpose(1, 2))
        c = (cx.square().sum(-1) - r.square()).unsqueeze(1)
        disc = b.square() - a * c
        root = disc.clamp_min(0).sqrt()
        nearest = torch.full_like(disc, torch.inf)
        for hit in ((-b - root) / a, (-b + root) / a):
            z = oz + hit * dz
            valid = (disc >= 0) & (hit >= 0) & (z >= 0) & (z <= h[:, None])
            nearest = torch.minimum(nearest, hit.masked_fill(~valid, torch.inf))
        dz_safe = torch.where(dz.abs() > 1e-8, dz, 1e-8)
        for z_cap in (torch.zeros_like(h), h):
            hit = (z_cap[:, None] - oz) / dz_safe
            xy = cx[:, None] + hit.unsqueeze(-1) * dxy.unsqueeze(-2)
            valid = (hit >= 0) & (dz.abs() > 1e-8) & (xy.square().sum(-1) <= r[:, None].square())
            nearest = torch.minimum(nearest, hit.masked_fill(~valid, torch.inf))
        distance, ids = nearest.masked_fill(r[:, None] <= 0, torch.inf).min(dim=-1)
        ground = (-oz / dz_safe).squeeze(-1).masked_fill(dz.squeeze(-1) >= -1e-8, torch.inf)
        ids = torch.where(distance <= ground, ids, -2)
        distance = torch.minimum(distance, ground)
        all_ids.append(torch.where(distance <= max_range, ids, -1))
        all_dist.append(distance.clamp_max(max_range))
    return torch.cat(all_dist, dim=1), torch.cat(all_ids, dim=1)


def add_collision_slots(spec) -> None:
    """Compile 40 collidable mocap bodies once. Per-world size and pose are set at reset."""
    import mujoco

    for slot in range(N_CYLINDERS):
        name = f"ego_cylinder_{slot:02d}"
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0.0, 0.0, -10.0])
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.30, 0.85, 0.0],
            group=4,
            contype=1,
            conaffinity=1,
            rgba=[0.72, 0.25, 0.18, 1.0],
        )


class CylinderCollisionSlots:
    def __init__(self, sim):
        import mujoco

        self.sim = sim
        model = sim.mj_model
        self.geom_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"ego_cylinder_{i:02d}")
            for i in range(N_CYLINDERS)
        ]
        self.body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"ego_cylinder_{i:02d}")
            for i in range(N_CYLINDERS)
        ]
        self.mocap_ids = model.body_mocapid[self.body_ids].tolist()
        sim.expand_model_fields(("geom_size",))

    def configure(self, columns: torch.Tensor) -> None:
        # The compiled radius bounds the entire curriculum, including narrow columns.
        self.sim.model.geom_size[:, self.geom_ids, 0] = columns[..., 2].clamp_min(0.01)
        self.sim.model.geom_size[:, self.geom_ids, 1] = (0.5 * columns[..., 3]).clamp_min(0.01)
        self.move(columns)

    def move(self, columns: torch.Tensor) -> None:
        self.sim.data.mocap_pos[:, self.mocap_ids, :2] = columns[..., :2]
        self.sim.data.mocap_pos[:, self.mocap_ids, 2] = torch.where(
            columns[..., 2] > 0, 0.5 * columns[..., 3], -10.0
        )
