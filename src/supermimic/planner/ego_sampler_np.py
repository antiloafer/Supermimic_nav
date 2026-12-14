"""Dependency-free Phase 2 inference and committed-plan encoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from supermimic.planner.footstep_sampler_np import SAMPLER_NUM_MODES, decode_sampler_output_np
from supermimic.planner.types import FootstepTarget, world_to_local_pose_np

EGO_PATH_NUM_WAYPOINTS = 12
EGO_PATH_WAYPOINT_DIM = 5
EGO_PATH_LOOKAHEAD_M = 3.0
EGO_PATH_HEATMAP_SIGMA_M = 0.12
EGO_HORIZON = 6
EGO_HIDDEN_DIM = 128
EGO_RAW_DIM = 166
EGO_INPUT_NAMES = (
    "local_grid",
    "obs_state",
    "local_ref_path",
    "step_delta",
    "prev_plan_shifted",
    "h_prev",
)
EGO_OUTPUT_NAMES = ("raw_output", "h_next")
EGO_WEIGHT_SCHEMA = 2


def ego_input_shapes(obs_dim: int) -> tuple[tuple[int, ...], ...]:
    if obs_dim not in (34, 40):
        raise ValueError("Teacher obs_dim must be 34 or 40")
    return (
        (4, 64, 64),
        (obs_dim,),
        (EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM),
        (3,),
        (28,),
        (EGO_HIDDEN_DIM,),
    )


def grid_coordinates() -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, 4, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"))[None]


def grid_cell_centers() -> np.ndarray:
    """Return ``(1, 64, 64, 2)`` float32 grid cell centers in ``F_stance_td``."""
    x, y = np.meshgrid(
        -1.0 + 0.07 * (np.arange(64) + 0.5),
        -2.24 + 0.07 * (np.arange(64) + 0.5),
        indexing="ij",
    )
    return np.stack((x, y), axis=-1)[None].astype(np.float32, copy=False)


_DEFAULT_CELL_XY = grid_cell_centers()


def splat_ref_path_heatmap_np(
    local_ref_path: np.ndarray,
    *,
    cell_xy: np.ndarray | None = None,
    sigma_m: float = EGO_PATH_HEATMAP_SIGMA_M,
) -> np.ndarray:
    """Splat ``local_ref_path`` polyline into a ``(B, 1, 64, 64)`` or ``(1, 64, 64)`` heatmap."""
    sigma = float(sigma_m)
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError(f"sigma_m must be finite and > 0, got {sigma_m}")
    ref = np.asarray(local_ref_path, dtype=np.float32)
    single = ref.ndim == 2
    if single:
        ref = ref[None]
    if ref.ndim != 3 or ref.shape[1] < 2 or ref.shape[2] < 2:
        raise ValueError(
            f"Expected local_ref_path with shape (B, 12, 5) or (12, 5), got {ref.shape}"
        )
    q = _DEFAULT_CELL_XY if cell_xy is None else np.asarray(cell_xy, dtype=np.float32)
    if q.ndim == 3:
        q = q[None]
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 2:
        raise ValueError(f"Expected cell_xy with shape (1, H, W, 2), got {q.shape}")

    # Do not pre-clip out-of-grid waypoints so segment slopes inside the grid stay exact.
    pts = ref[..., :2]
    a = pts[:, :-1, :]
    v = pts[:, 1:, :] - a
    l2 = v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + np.float32(1e-8)

    batch, h, w = pts.shape[0], q.shape[1], q.shape[2]
    qx = q[..., 0]
    qy = q[..., 1]
    d2_min = np.full((batch, h, w), np.float32(np.inf), dtype=np.float32)
    for k in range(a.shape[1]):
        vx_k = v[:, k, 0][:, None, None]
        vy_k = v[:, k, 1][:, None, None]
        dx = qx - a[:, k, 0][:, None, None]
        dy = qy - a[:, k, 1][:, None, None]
        alpha = np.clip(
            (dx * vx_k + dy * vy_k) / l2[:, k][:, None, None],
            np.float32(0.0),
            np.float32(1.0),
        )
        ex = dx - alpha * vx_k
        ey = dy - alpha * vy_k
        np.minimum(d2_min, ex * ex + ey * ey, out=d2_min)

    d2_min *= np.float32(-1.0 / (2.0 * sigma * sigma))
    np.exp(d2_min, out=d2_min)
    heat = d2_min[:, None, :, :]
    return heat[0] if single else heat


class EgoSampler(Protocol):
    obs_dim: int

    def forward_raw(self, *inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class PlanKStep:
    """One alternating plan, with at most six valid world-frame targets."""

    steps: tuple[FootstepTarget, ...]

    def __post_init__(self) -> None:
        if len(self.steps) > EGO_HORIZON:
            raise ValueError("Teacher plans contain at most six steps")
        if any(a.foot == b.foot for a, b in zip(self.steps, self.steps[1:])):
            raise ValueError("Teacher steps must alternate feet")

    def encode_history(self, stance: np.ndarray, yaw: float, swing_foot: int) -> np.ndarray:
        history = np.zeros(28, dtype=np.float32)
        for k, step in enumerate(self.steps[:4]):
            if step.foot != (swing_foot if k % 2 == 0 else 1 - swing_foot):
                break
            p, angle = world_to_local_pose_np(step.pos, step.yaw, stance, yaw)
            history[6 * k : 6 * k + 6] = (
                *p[:2],
                np.cos(angle),
                np.sin(angle),
                step.step_duration,
                step.is_stop,
            )
            history[24 + k] = 1
            stance, yaw = step.pos, step.yaw
        return history


def decode_ego_output(raw_output: np.ndarray, obs_state: np.ndarray, **kwargs):
    return decode_sampler_output_np(
        raw_output, obs_state, horizon_steps=EGO_HORIZON, num_modes=SAMPLER_NUM_MODES, **kwargs
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


class NumpyEgoFootstepSampler:
    """The CNN, PathHeatmapSplat, and PyTorch-compatible GRU gates, evaluated with NumPy only."""

    def __init__(self, obs_dim: int, weights: dict[str, np.ndarray]):
        self.obs_dim = obs_dim
        self.input_shapes = ego_input_shapes(obs_dim)
        layout = {
            "grid_proj": (128, 384),
            "path_fc": (64, EGO_PATH_NUM_WAYPOINTS * EGO_PATH_WAYPOINT_DIM),
            "state_fc1": (64, obs_dim + 31),
            "state_fc2": (64, 64),
            "head_fc": (128, 128),
            "head_out": (EGO_RAW_DIM, 128),
            "bottleneck": (24, 66, 1, 1),
        }
        layout.update(
            {
                f"convs.{i}": (b, a, 3, 3)
                for i, (a, b) in enumerate(zip((5, 16, 32, 48), (16, 32, 48, 64), strict=True))
            }
        )
        shapes = {f"{key}.weight": shape for key, shape in layout.items()}
        shapes.update({f"{key}.bias": (shape[0],) for key, shape in layout.items()})
        shapes.update(
            {
                "gru.weight_ih": (384, 256),
                "gru.weight_hh": (384, 128),
                "gru.bias_ih": (384,),
                "gru.bias_hh": (384,),
            }
        )
        self.weights = {}
        for key, shape in shapes.items():
            if key not in weights:
                raise ValueError(f"Missing Teacher weight {key}")
            arr = np.array(weights[key], dtype=np.float32, order="C", copy=True)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(
                    f"Invalid Teacher weight {key}, expected finite values of shape {shape}"
                )
            self.weights[key] = arr
        self._coords = grid_coordinates()
        self._cell_xy = grid_cell_centers()

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.weights[f"{name}.weight"].T + self.weights[f"{name}.bias"]

    def forward_raw(self, *inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(inputs) != len(self.input_shapes):
            raise ValueError("Teacher requires six inputs")
        arrays = tuple(np.asarray(x, dtype=np.float32) for x in inputs)
        single = arrays[0].ndim == 3
        if single:
            arrays = tuple(x[None] for x in arrays)
        batch = arrays[0].shape[0]
        for name, x, shape in zip(EGO_INPUT_NAMES, arrays, self.input_shapes, strict=True):
            if x.shape != (batch, *shape):
                raise ValueError(f"Invalid {name} shape {x.shape}, expected {(batch, *shape)}")
        grid, obs, local_ref_path, delta, prev, h_prev = arrays
        path_heat = splat_ref_path_heatmap_np(local_ref_path, cell_xy=self._cell_xy)
        grid = np.concatenate((grid, path_heat), axis=1)
        for i in range(4):
            weight = self.weights[f"convs.{i}.weight"]
            bias = self.weights[f"convs.{i}.bias"]
            padded = np.pad(grid, ((0, 0), (0, 0), (1, 1), (1, 1)))
            windows = sliding_window_view(padded, (3, 3), axis=(2, 3))[:, :, ::2, ::2]
            cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
                batch, windows.shape[2], windows.shape[3], -1
            )
            grid = _silu(cols @ weight.reshape(weight.shape[0], -1).T + bias).transpose(0, 3, 1, 2)
        grid = np.concatenate((grid, np.broadcast_to(self._coords, (batch, 2, 4, 4))), axis=1)
        grid = np.einsum("bchw,oc->bohw", grid, self.weights["bottleneck.weight"][:, :, 0, 0])
        grid = grid + self.weights["bottleneck.bias"][None, :, None, None]
        grid_features = self._linear(_silu(grid).reshape(batch, 384), "grid_proj")
        path_features = _silu(
            self._linear(
                local_ref_path.reshape(batch, EGO_PATH_NUM_WAYPOINTS * EGO_PATH_WAYPOINT_DIM),
                "path_fc",
            )
        )
        state = np.concatenate((obs, delta, prev), axis=-1)
        state = _silu(self._linear(_silu(self._linear(state, "state_fc1")), "state_fc2"))
        features = np.concatenate((grid_features, path_features, state), axis=-1)
        w = self.weights
        ir, iz, inn = np.split(features @ w["gru.weight_ih"].T + w["gru.bias_ih"], 3, axis=-1)
        hr, hz, hn = np.split(h_prev @ w["gru.weight_hh"].T + w["gru.bias_hh"], 3, axis=-1)
        z = _sigmoid(iz + hz)
        n = np.tanh(inn + _sigmoid(ir + hr) * hn)
        h_next = n + z * (h_prev - n)
        raw = self._linear(_silu(self._linear(h_next, "head_fc")), "head_out")
        return (raw[0], h_next[0]) if single else (raw, h_next)

    def save_npz(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as target:
            np.savez_compressed(
                target, version=EGO_WEIGHT_SCHEMA, obs_dim=self.obs_dim, **self.weights
            )
        return path

    @classmethod
    def load_npz(cls, path: str | Path) -> NumpyEgoFootstepSampler:
        with np.load(path, allow_pickle=False) as data:
            if "version" not in data or int(data["version"]) != EGO_WEIGHT_SCHEMA:
                version_val = int(data["version"]) if "version" in data else None
                raise ValueError(
                    f"Unsupported Teacher weight schema {version_val!r}; "
                    f"expected {EGO_WEIGHT_SCHEMA}"
                )
            obs_dim = int(data["obs_dim"])
            weights = {key: data[key] for key in data.files if key not in ("version", "obs_dim")}
        return cls(obs_dim, weights)


def shift_ego_grid(grid: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Nearest-neighbor touchdown-frame resampling for the DS exit hypotheses."""
    c, s = np.cos(delta[2]), np.sin(delta[2])
    x, y = np.meshgrid(
        -1.0 + 0.07 * (np.arange(64) + 0.5),
        -2.24 + 0.07 * (np.arange(64) + 0.5),
        indexing="ij",
    )
    i = np.floor((delta[0] + c * x - s * y + 1.0) / 0.07).astype(int)
    j = np.floor((delta[1] + s * x + c * y + 2.24) / 0.07).astype(int)
    valid = (i >= 0) & (i < 64) & (j >= 0) & (j < 64)
    shifted = np.zeros_like(grid)
    shifted[2] = 1.0
    shifted[:, valid] = grid[:, i[valid], j[valid]]
    return shifted


def shift_ref_path_np(ref_path: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Transform ``local_ref_path (..., 12, 5)`` by ``delta = [dx, dy, dpsi]`` (``left_to_right``)."""
    ref = np.asarray(ref_path, dtype=np.float32)
    d = np.asarray(delta, dtype=np.float32)
    if ref.ndim < 2 or ref.shape[-1] != EGO_PATH_WAYPOINT_DIM:
        raise ValueError(
            f"Expected ref_path with shape (..., {EGO_PATH_WAYPOINT_DIM}), got {ref.shape}"
        )
    if d.shape[-1] != 3:
        raise ValueError(f"Expected delta with shape (..., 3), got {d.shape}")
    c = np.cos(d[..., 2])
    s = np.sin(d[..., 2])
    rot = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2).astype(
        np.float32, copy=False
    )
    d_xy = d[..., :2] if d.ndim == 1 else d[..., None, :2]
    out = ref.astype(np.float32, copy=True)
    out[..., :2] = (out[..., :2] - d_xy) @ rot
    out[..., 2:4] = out[..., 2:4] @ rot
    return out
