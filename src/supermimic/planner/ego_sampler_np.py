"""Dependency-free Phase 2 inference and committed-plan encoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from supermimic.planner.footstep_sampler_np import SAMPLER_NUM_MODES, decode_sampler_output_np
from supermimic.planner.types import FootstepTarget, world_to_local_pose_np

EGO_HORIZON = 6
EGO_HIDDEN_DIM = 128
EGO_RAW_DIM = 166
EGO_INPUT_NAMES = (
    "local_grid",
    "obs_state",
    "ego_intent",
    "step_delta",
    "prev_plan_shifted",
    "h_prev",
)
EGO_OUTPUT_NAMES = ("raw_output", "h_next")
EGO_WEIGHT_SCHEMA = 1


def ego_input_shapes(obs_dim: int) -> tuple[tuple[int, ...], ...]:
    if obs_dim not in (34, 40):
        raise ValueError("Teacher obs_dim must be 34 or 40")
    return ((4, 64, 64), (obs_dim,), (10,), (3,), (28,), (EGO_HIDDEN_DIM,))


def grid_coordinates() -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, 4, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"))[None]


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
    """The CNN and PyTorch-compatible GRU gates, evaluated with NumPy only."""

    def __init__(self, obs_dim: int, weights: dict[str, np.ndarray]):
        self.obs_dim = obs_dim
        self.input_shapes = ego_input_shapes(obs_dim)
        layout = {
            "grid_proj": (128, 384),
            "state_fc1": (64, obs_dim + 41),
            "state_fc2": (64, 64),
            "head_fc": (128, 128),
            "head_out": (EGO_RAW_DIM, 128),
            "bottleneck": (24, 66, 1, 1),
        }
        layout.update(
            {
                f"convs.{i}": (b, a, 3, 3)
                for i, (a, b) in enumerate(zip((4, 16, 32, 48), (16, 32, 48, 64), strict=True))
            }
        )
        shapes = {f"{key}.weight": shape for key, shape in layout.items()}
        shapes.update({f"{key}.bias": (shape[0],) for key, shape in layout.items()})
        shapes.update(
            {
                "gru.weight_ih": (384, 192),
                "gru.weight_hh": (384, 128),
                "gru.bias_ih": (384,),
                "gru.bias_hh": (384,),
            }
        )
        self.weights = {}
        for key, shape in shapes.items():
            arr = np.array(weights[key], dtype=np.float32, order="C", copy=True)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(
                    f"Invalid Teacher weight {key}, expected finite values of shape {shape}"
                )
            self.weights[key] = arr
        self._coords = grid_coordinates()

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
        grid, obs, intent, delta, prev, h_prev = arrays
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
        state = np.concatenate((obs, intent, delta, prev), axis=-1)
        state = _silu(self._linear(_silu(self._linear(state, "state_fc1")), "state_fc2"))
        features = np.concatenate((grid_features, state), axis=-1)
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
            if int(data["version"]) != EGO_WEIGHT_SCHEMA:
                raise ValueError("Unsupported Teacher weight schema")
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


def shift_ego_intent(intent: np.ndarray, delta: np.ndarray) -> np.ndarray:
    c, s = np.cos(delta[2]), np.sin(delta[2])
    rotation = np.array(((c, -s), (s, c)), dtype=np.float32)
    shifted = intent.copy()
    shifted[2:4] = intent[2:4] @ rotation
    shifted[5:7] = (intent[5:7] - delta[:2]) @ rotation
    shifted[7:9] = intent[7:9] @ rotation
    return shifted
