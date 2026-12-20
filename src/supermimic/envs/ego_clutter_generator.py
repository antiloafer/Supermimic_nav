"""Cylinder curriculum shared by analytic sensing, demonstrations and mjlab."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from supermimic.kinematics.ego_sensor_geometry import mid360_unit_rays
from supermimic.planner.path_utils import SE2Path, compute_se2_progress_np
from supermimic.planner.types import wrap_to_pi_np

N_CYLINDERS = 40
INTENT_NODES = 64
FIELD_MIN = np.array((-3.0, -4.5))
FIELD_MAX = np.array((16.0, 4.5))
GEO_RES = 0.20
_GEO_SHAPE = tuple(np.rint((FIELD_MAX - FIELD_MIN) / GEO_RES).astype(int) + 1)
_GRID = np.moveaxis(np.indices(_GEO_SHAPE), 0, -1) * GEO_RES + FIELD_MIN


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


def _sample_intent(rng: np.random.Generator) -> tuple[SE2Path, bool]:
    """Sample displacement, curvature and heading before seeing any obstacles."""
    start = rng.uniform((0.6, -0.6), (1.2, 0.6))
    yaw = rng.uniform(-0.16, 0.16)
    t = np.linspace(0, 1, INTENT_NODES)
    u = rng.random()
    sign = rng.choice((-1, 1))
    if u < 0.12:
        xy = np.tile(start, (len(t), 1))
        psi = yaw + t * sign * math.radians(rng.uniform(45, 165))
    else:
        if u < 0.34:
            angle = sign * rng.uniform(1.35, 1.79) if u < 0.23 else math.pi + rng.uniform(-0.2, 0.2)
            length = rng.uniform(0.20, 1.6)
            direction = np.full_like(t, yaw + angle)
            psi = np.full_like(t, yaw)
        else:
            # Bias terminal examples toward lengths with room for a large final turn.
            length = rng.uniform(0.5, 3.5) if u < 0.62 else 3.5 + 7.0 * rng.random() ** 2
            # Continuous bend location and sharpness span arcs, S curves and corners.
            bend = rng.uniform(0.24, 0.76)
            wave = np.sin(rng.uniform(1.0, 2.0) * math.pi * t)
            corner = np.tanh((t - bend) / rng.uniform(0.015, 0.3))
            mix = rng.random()
            curve = mix * wave + (1 - mix) * corner
            amplitude = rng.uniform(-1.15, 1.15) if rng.random() > 0.2 else 0.0
            direction = yaw + amplitude * (curve - curve.mean())
            psi = direction.copy()
        tangent = 0.5 * (direction[1:] + direction[:-1])
        delta = np.column_stack((np.cos(tangent), np.sin(tangent))) * length / len(tangent)
        xy = np.vstack((start, start + delta.cumsum(axis=0)))
        if np.any(np.abs(xy[:, 1]) > 4.0):
            return _sample_intent(rng)
        w = np.clip(1 - (1 - t) * length / min(length, rng.uniform(1, 1.5)), 0, 1)
        goal = rng.uniform(-math.pi, math.pi)
        psi += w**2 * (3 - 2 * w) * float(wrap_to_pi_np(goal - psi[-1]))
    s = compute_se2_progress_np(xy, psi, stationary_yaw_scale=0.5)
    # At ~0.20 m per landing, 4.8 m leaves eight of 32 steps for docking.
    # Longer forest routes still train cruise and occasionally the whole approach.
    terminal_probability = 0.45 if s[-1] < 6.5 else 0.05
    terminal = s[-1] <= 4.8 or rng.random() < terminal_probability
    return SE2Path(xy, psi, 0.0, s), bool(terminal)


def _scatter(
    rng,
    path,
    density,
    *,
    low_frac: float = 0.30,
    dyn_frac: float = 0.16,
    corridor_dyn_prob: float = 0.35,
    path_low_pillar_prob: float = 0.0,
):
    cols = np.zeros((N_CYLINDERS, 6), dtype=np.float32)
    count = min(N_CYLINDERS, round(density * np.prod(FIELD_MAX - FIELD_MIN)))
    n = 0

    def add(p, r, fixed=False, vel=None, force_low=False):
        nonlocal n
        if n == count or np.any(p < FIELD_MIN + r) or np.any(p > FIELD_MAX - r):
            return False
        if np.min(np.linalg.norm(path.xy[[0, -1]] - p, axis=1)) < r + 0.85:
            return False
        if np.any(np.linalg.norm(cols[:n, :2] - p, axis=1) < r + cols[:n, 2] + 0.85):
            return False
        if force_low:
            h = rng.uniform(0.12, 0.20)
        else:
            h = rng.uniform(0.12, 0.20) if rng.random() < low_frac else rng.uniform(0.30, 1.80)
        cols[n, :4] = (*p, r, h)
        if vel is not None:
            cols[n, 4:] = vel
        elif not fixed and rng.random() < dyn_frac:
            a = rng.uniform(-math.pi, math.pi)
            cols[n, 4:] = rng.uniform(0.15, 0.65) * np.array([math.cos(a), math.sin(a)])
        n += 1
        return True

    if path.s_end >= 3.5 and rng.random() < min(0.85, 2.5 * density):
        idx = int(np.searchsorted(path.s, rng.uniform(1.6, min(3.7, path.s_end - 1.3))))
        along = path.xy[idx + 1] - path.xy[idx - 1]
        along /= np.linalg.norm(along)
        lateral = np.array([-along[1], along[0]])
        r = rng.uniform(0.17, 0.29)
        spacing = 2 * r + rng.uniform(0.851, 0.875)
        # The 0.85 m gap is impassable after inflating both columns by 0.44 m.
        for side in (-1, 1):
            add(path.xy[idx] + side * 0.5 * spacing * lateral, r, True)
        if rng.random() < 0.65:
            for side in (-1, 1):
                add(path.xy[idx] + spacing * (1.35 * side * lateral - 0.55 * along), r, True)

    if path_low_pillar_prob > 0.0 and count > 0 and path.s_end >= 2.2 and rng.random() < path_low_pillar_prob:
        n_low = int(rng.integers(1, 3))
        for j in range(n_low):
            s_hi = max(1.3, min(path.s_end - 1.0, 5.8))
            s_lo = min(1.25, 0.5 * s_hi)
            s_target = rng.uniform(s_lo, s_hi) if j == 0 else rng.uniform(max(s_lo, 0.5 * s_hi), s_hi)
            idx = int(np.clip(np.searchsorted(path.s, s_target), 1, len(path.xy) - 2))
            tangent = path.xy[idx + 1] - path.xy[idx - 1]
            t_norm = float(np.linalg.norm(tangent))
            if t_norm > 1e-6:
                along = tangent / t_norm
            else:
                along = np.array([math.cos(float(path.psi[idx])), math.sin(float(path.psi[idx]))])
            lateral = np.array([-along[1], along[0]])
            lat_off = rng.uniform(-0.28, 0.28)
            r_low = rng.uniform(0.10, 0.28)
            add(path.xy[idx] + lat_off * lateral, r_low, fixed=True, force_low=True)

    if count > 0 and path.s_end >= 2.2 and rng.random() < corridor_dyn_prob:
        n_corr = int(rng.integers(1, 3))
        for j in range(n_corr):
            s_hi = max(1.25, min(path.s_end - 0.9, 5.5))
            s_lo = min(1.2, 0.5 * s_hi)
            s_target = rng.uniform(s_lo, s_hi) if j == 0 else rng.uniform(max(s_lo, 0.5 * s_hi), s_hi)
            idx = int(np.clip(np.searchsorted(path.s, s_target), 1, len(path.xy) - 2))
            p_cross = path.xy[idx]
            tangent = path.xy[idx + 1] - path.xy[idx - 1]
            t_norm = float(np.linalg.norm(tangent))
            if t_norm > 1e-6:
                along = tangent / t_norm
            else:
                along = np.array([math.cos(float(path.psi[idx])), math.sin(float(path.psi[idx]))])
            lateral = np.array([-along[1], along[0]])
            speed = rng.uniform(0.20, 0.58)
            r_dyn = rng.uniform(0.10, 0.26)
            if rng.random() < 0.65:
                side = float(rng.choice((-1.0, 1.0)))
                ang_j = rng.uniform(-0.25, 0.25)
                base_dir = -side * lateral
                c_j, s_j = math.cos(ang_j), math.sin(ang_j)
                v_dir = np.array([c_j * base_dir[0] - s_j * base_dir[1], s_j * base_dir[0] + c_j * base_dir[1]])
                lead_hi = max(0.95, min(3.2, speed * max(2.0, s_target / 0.45)))
                lead_d = rng.uniform(0.95, lead_hi)
                p0 = p_cross - lead_d * v_dir + rng.uniform(-0.25, 0.25) * along
            else:
                ang_j = rng.uniform(-0.30, 0.30)
                c_j, s_j = math.cos(ang_j), math.sin(ang_j)
                v_dir = np.array([-(c_j * along[0] - s_j * along[1]), -(s_j * along[0] + c_j * along[1])])
                lead_hi = max(1.4, min(3.8, speed * max(2.2, s_target / 0.40)))
                lead_d = rng.uniform(1.4, lead_hi)
                p0 = p_cross - lead_d * v_dir + rng.uniform(-0.35, 0.35) * lateral
            add(p0, r_dyn, vel=speed * v_dir)

    for p in rng.uniform(FIELD_MIN, FIELD_MAX, (600, 2)):
        if n >= count:
            break
        add(p, rng.uniform(0.08, 0.30))
    return cols


def _grid_edges():
    ids = np.arange(np.prod(_GEO_SHAPE)).reshape(_GEO_SHAPE)
    pairs = [
        (ids[:-1], ids[1:]),
        (ids[:, :-1], ids[:, 1:]),
        (ids[:-1, :-1], ids[1:, 1:]),
        (ids[:-1, 1:], ids[1:, :-1]),
    ]
    return tuple(np.concatenate([pair[j].ravel() for pair in pairs]) for j in (0, 1))


_SRC, _DST = _grid_edges()
_EDGE_LEN = np.linalg.norm(_GRID.reshape(-1, 2)[_SRC] - _GRID.reshape(-1, 2)[_DST], axis=1)


def _geodesic(path, columns):
    """One reverse Dijkstra. Predecessors follow the discrete downhill direction."""
    static = columns[(columns[:, 2] > 0) & (columns[:, 4:] == 0).all(axis=1)]
    centers, radii = static[:, :2], static[:, 2] + 0.44
    grid = _GRID.reshape(-1, 2)
    free = np.ones(len(grid), dtype=bool)
    for (x, y), r in zip(centers, radii, strict=True):
        free &= (grid[:, 0] - x) ** 2 + (grid[:, 1] - y) ** 2 > r * r

    def clear(a, b):
        ab = b - a
        diff = centers - a[..., None, :]
        dot = (diff * ab[..., None, :]).sum(-1)
        t = np.clip(dot / np.maximum((ab * ab).sum(-1, keepdims=True), 1e-12), 0, 1)
        return (((diff - t[..., None] * ab[..., None, :]) ** 2).sum(-1) > radii**2).all(-1)

    valid = free[_SRC] & free[_DST]
    # Only edges close to the inflated boundary can graze a cylinder.
    for (x, y), r in zip(centers, radii, strict=True):
        near = np.flatnonzero(
            free & ((grid[:, 0] - x) ** 2 + (grid[:, 1] - y) ** 2 < r * r + 2 * GEO_RES**2)
        )
        mask = valid & np.isin(_SRC, near)
        a, b = grid[_SRC[mask]], grid[_DST[mask]]
        v = b - a
        d = a - (x, y)
        t = np.clip(-(v * d).sum(1) / (v * v).sum(1), 0, 1)
        valid[mask] &= ((d + t[:, None] * v) ** 2).sum(1) > r * r
    graph = csr_matrix((_EDGE_LEN[valid], (_SRC[valid], _DST[valid])), shape=(len(grid),) * 2)
    start, goal = np.ravel_multi_index(
        np.rint((path.xy[[0, -1]] - FIELD_MIN) / GEO_RES).astype(int).T, _GEO_SHAPE
    )
    dist, pred = dijkstra(graph, directed=False, indices=goal, return_predecessors=True)
    if not np.isfinite(dist[start]):
        return None
    if clear(path.xy[:-1], path.xy[1:]).all():
        guide = path.xy.copy()
    else:
        nodes = [start]
        while nodes[-1] != goal:
            nodes.append(pred[nodes[-1]])
        points = np.vstack((path.xy[0], grid[nodes], path.xy[-1]))
        guide = [points[0]]
        i = 0
        while i < len(points) - 1:
            i += 1 + int(np.flatnonzero(clear(points[i], points[i + 1 :]))[-1])
            guide.append(points[i])
        guide = np.asarray(guide)
    field = dist.reshape(_GEO_SHAPE)
    blocked = ~np.isfinite(field)
    depth, nearest = distance_transform_edt(blocked, return_indices=True)
    # Extend uphill from reachable cells to avoid infinite finite differences at walls.
    extension = field[tuple(nearest)] + 2 * GEO_RES * depth
    field[blocked] = gaussian_filter(extension, sigma=0.8)[blocked]
    return field.astype(np.float32), guide


def sample_unified_se2_scenario(
    seed: int,
    density: float = 0.18,
    *,
    low_frac: float = 0.30,
    dyn_frac: float = 0.16,
    corridor_dyn_prob: float = 0.35,
    path_low_pillar_prob: float = 0.0,
) -> dict[str, Any]:
    """The actor sees only intent. The guide and field are offline and critic data."""
    if not 0 <= density <= 0.45:
        raise ValueError("density must be in [0, 0.45]")
    rng = np.random.default_rng(seed)
    intent, terminal = _sample_intent(rng)
    for _ in range(64):
        columns = _scatter(
            rng,
            intent,
            density,
            low_frac=low_frac,
            dyn_frac=dyn_frac,
            corridor_dyn_prob=corridor_dyn_prob,
            path_low_pillar_prob=path_low_pillar_prob,
        )
        result = _geodesic(intent, columns)
        if result is not None:
            field, guide = result
            return {
                "intent_path": intent,
                "columns": columns,
                "guide_path_xy": guide,
                "is_terminal": terminal,
                "geo_dist_map": field,
                "geo_origin": FIELD_MIN.copy(),
                "geo_res": GEO_RES,
            }
    raise RuntimeError(f"Could not connect endpoints for seed {seed}")


def advance_cylinders(columns: torch.Tensor, dt: float) -> None:
    """Move slots in-place with boundary reflection and clearance from static columns."""
    xy, radius, vel = columns[..., :2], columns[..., 2], columns[..., 4:6]
    moving = vel.square().sum(-1) > 0
    proposed = xy + vel * dt
    low = columns.new_tensor(tuple(FIELD_MIN)) + radius.unsqueeze(-1)
    high = columns.new_tensor(tuple(FIELD_MAX)) - radius.unsqueeze(-1)
    reflect = (((proposed < low) & (vel < 0)) | ((proposed > high) & (vel > 0))) & moving.unsqueeze(
        -1
    )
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
            size=[0.30, 0.90, 0.0],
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
