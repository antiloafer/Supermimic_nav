"""GPU-batched random SE(2) path & dynamic obstacle generator with compact ring table (Decision B1).

Decouples full path/obstacle storage from ``ReplayBuffer.extra_state`` so per-row replay
overhead is strictly ``8 B/row`` (``path_episode_id: int32`` + ``path_s_cursor: float32`` =
``31.25 MiB`` at ``4096 x 1000``), keeping total path memory well below the ``64 MiB`` gate.

All hot-path operations (``allocate_and_write``, ``sample_episodes``, ``resample_local``,
``encode_obstacles_local``, ``advance_cursor``, ``is_valid``) are fully vectorized on CPU
and CUDA with zero GPU->CPU synchronization.

Zero ``mjlab`` / ``mujoco`` imports in this module so it can be reused cleanly across training,
offline evaluation, and standalone unit tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch

from supermimic.planner.path_utils import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_LOOKAHEAD_M,
    DEFAULT_PATH_NUM_WAYPOINTS,
    DEFAULT_YAW_PROGRESS_SCALE,
    OBS_TUBE_SLOT_DIM,
    PATH_WAYPOINT_DIM,
    SE2Path,
)
from supermimic.planner.types import DynamicObstacleTube

# ---------------------------------------------------------------------------
# Locked Constants & Path Families (Decision B1)
# ---------------------------------------------------------------------------

PATH_EXTRA_STATE_BYTES_PER_ROW: int = 8  # int32 path_episode_id (4 B) + float32 path_s_cursor (4 B)
PATH_KNOT_DIM: int = 5  # [x, y, psi, v_ref, s]
DEFAULT_PATH_TABLE_CAPACITY: int = 16384
DEFAULT_PATH_NUM_KNOTS: int = 32
INVALID_EPISODE_ID: int = -1
_INT32_NONNEG_RANGE: int = 1 << 31  # 2_147_483_648 (IDs stay in [0, 2^31 - 1], skipping -1)


class PathFamily(IntEnum):
    """Canonical 8 random SE(2) path families for training & pseudo-label generation."""

    STRAIGHT = 0
    ARC = 1
    S_CURVE = 2
    STRAFE = 3
    BACKWARD = 4
    INPLACE_TURN = 5
    MID_STOP = 6
    TERMINAL_STOP = 7


PATH_STRAIGHT: int = int(PathFamily.STRAIGHT)
PATH_ARC: int = int(PathFamily.ARC)
PATH_S_CURVE: int = int(PathFamily.S_CURVE)
PATH_STRAFE: int = int(PathFamily.STRAFE)
PATH_BACKWARD: int = int(PathFamily.BACKWARD)
PATH_INPLACE_TURN: int = int(PathFamily.INPLACE_TURN)
PATH_MID_STOP: int = int(PathFamily.MID_STOP)
PATH_TERMINAL_STOP: int = int(PathFamily.TERMINAL_STOP)
NUM_PATH_FAMILIES: int = len(PathFamily)

PATH_FAMILY_NAMES: tuple[str, ...] = (
    "straight",
    "arc",
    "s_curve",
    "strafe",
    "backward",
    "inplace_turn",
    "mid_stop",
    "terminal_stop",
)

DEFAULT_PATH_FAMILY_WEIGHTS: tuple[float, ...] = (
    0.18,  # straight
    0.16,  # arc
    0.14,  # s_curve
    0.10,  # strafe
    0.10,  # backward
    0.10,  # inplace_turn
    0.10,  # mid_stop
    0.12,  # terminal_stop
)


# ---------------------------------------------------------------------------
# Internal Math Helpers
# ---------------------------------------------------------------------------


def _wrap_to_pi_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _sample_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    u = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    return float(low) + (float(high) - float(low)) * u


def _sample_sign(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    u = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    return torch.where(u < 0.5, torch.full_like(u, -1.0), torch.full_like(u, 1.0))


def _validate_range(pair: tuple[float, float], name: str, *, min_val: float | None = None) -> None:
    lo, hi = float(pair[0]), float(pair[1])
    if hi < lo:
        raise ValueError(f"{name} must have lo <= hi, got ({lo}, {hi}).")
    if min_val is not None and lo < min_val:
        raise ValueError(f"{name} lower bound must be >= {min_val}, got {lo}.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PathGeneratorCfg:
    """Configuration for :class:`RandomPathGenerator` and its :class:`EpisodePathTable`."""

    capacity_episodes: int = DEFAULT_PATH_TABLE_CAPACITY
    num_knots: int = DEFAULT_PATH_NUM_KNOTS
    max_obstacles: int = DEFAULT_OBS_NUM_SLOTS
    family_weights: tuple[float, ...] = DEFAULT_PATH_FAMILY_WEIGHTS

    # Path geometry & speed profiles
    length_range_m: tuple[float, float] = (3.0, 6.0)
    terminal_stop_length_range_m: tuple[float, float] = (1.5, 4.5)
    strafe_length_range_m: tuple[float, float] = (1.8, 3.8)
    backward_length_range_m: tuple[float, float] = (1.6, 3.5)

    cruise_speed_range_mps: tuple[float, float] = (0.35, 0.85)
    strafe_speed_range_mps: tuple[float, float] = (0.18, 0.42)
    backward_speed_range_mps: tuple[float, float] = (0.18, 0.42)

    arc_curvature_range_rad_per_m: tuple[float, float] = (0.18, 0.65)
    s_curve_amplitude_range_m: tuple[float, float] = (0.35, 1.05)
    inplace_turn_angle_range_rad: tuple[float, float] = (0.5, math.pi)
    yaw_progress_scale: float = DEFAULT_YAW_PROGRESS_SCALE

    mid_stop_frac_range: tuple[float, float] = (0.35, 0.65)
    mid_stop_width_frac: float = 0.14
    mid_stop_ramp_frac: float = 0.14
    mid_stop_resume_prob: float = 0.70
    terminal_decel_frac_range: tuple[float, float] = (0.25, 0.45)

    # 2D static & dynamic obstacle tube curriculum
    obstacle_prob: float = 0.50
    dynamic_frac: float = 0.45
    blocking_prob: float = 0.35
    obs_radius_range_m: tuple[float, float] = (0.18, 0.42)
    obs_max_speed_mps: float = 0.80
    obs_min_dynamic_speed_mps: float = 0.15
    obs_sigma_v_static: float = 0.02
    obs_sigma_v_dynamic_range: tuple[float, float] = (0.05, 0.14)
    obs_spawn_clearance_m: float = 0.85
    blocking_path_frac_range: tuple[float, float] = (0.38, 0.65)
    blocking_lateral_offset_m: float = 0.12
    ambient_lateral_range_m: tuple[float, float] = (0.55, 2.40)

    def __post_init__(self) -> None:
        if int(self.capacity_episodes) <= 0:
            raise ValueError(f"capacity_episodes must be >= 1, got {self.capacity_episodes}.")
        if int(self.num_knots) < 4:
            raise ValueError(
                f"num_knots must be >= 4 (ensures unambiguous shortest-arc +-pi turns), got {self.num_knots}."
            )
        if int(self.max_obstacles) < 0:
            raise ValueError(f"max_obstacles must be >= 0, got {self.max_obstacles}.")
        if len(self.family_weights) != NUM_PATH_FAMILIES:
            raise ValueError(
                f"family_weights must have length {NUM_PATH_FAMILIES}, got {len(self.family_weights)}."
            )
        if any(float(w) < 0.0 for w in self.family_weights) or sum(float(w) for w in self.family_weights) <= 0.0:
            raise ValueError(f"family_weights must be non-negative with positive sum, got {self.family_weights}.")
        _validate_range(self.length_range_m, "length_range_m", min_val=0.1)
        _validate_range(self.terminal_stop_length_range_m, "terminal_stop_length_range_m", min_val=0.1)
        _validate_range(self.strafe_length_range_m, "strafe_length_range_m", min_val=0.1)
        _validate_range(self.backward_length_range_m, "backward_length_range_m", min_val=0.1)
        _validate_range(self.cruise_speed_range_mps, "cruise_speed_range_mps", min_val=0.0)
        _validate_range(self.strafe_speed_range_mps, "strafe_speed_range_mps", min_val=0.0)
        _validate_range(self.backward_speed_range_mps, "backward_speed_range_mps", min_val=0.0)
        _validate_range(self.arc_curvature_range_rad_per_m, "arc_curvature_range_rad_per_m", min_val=0.0)
        _validate_range(self.s_curve_amplitude_range_m, "s_curve_amplitude_range_m", min_val=0.0)
        _validate_range(self.inplace_turn_angle_range_rad, "inplace_turn_angle_range_rad", min_val=1e-3)
        if float(self.inplace_turn_angle_range_rad[1]) > math.pi + 1e-6:
            raise ValueError(
                f"inplace_turn_angle_range_rad upper bound must be <= pi, got {self.inplace_turn_angle_range_rad[1]}."
            )
        if float(self.yaw_progress_scale) <= 0.0:
            raise ValueError(f"yaw_progress_scale must be > 0, got {self.yaw_progress_scale}.")
        _validate_range(self.mid_stop_frac_range, "mid_stop_frac_range", min_val=0.05)
        if float(self.mid_stop_frac_range[1]) > 0.95:
            raise ValueError(f"mid_stop_frac_range upper bound must be <= 0.95, got {self.mid_stop_frac_range[1]}.")
        _validate_range(self.terminal_decel_frac_range, "terminal_decel_frac_range", min_val=0.01)
        if float(self.terminal_decel_frac_range[1]) > 1.0:
            raise ValueError(
                f"terminal_decel_frac_range upper bound must be <= 1.0, got {self.terminal_decel_frac_range[1]}."
            )
        _validate_range(self.obs_radius_range_m, "obs_radius_range_m", min_val=0.0)
        _validate_range(self.obs_sigma_v_dynamic_range, "obs_sigma_v_dynamic_range", min_val=0.0)
        _validate_range(self.blocking_path_frac_range, "blocking_path_frac_range", min_val=0.05)
        _validate_range(self.ambient_lateral_range_m, "ambient_lateral_range_m", min_val=0.0)
        if float(self.obs_max_speed_mps) < 0.0:
            raise ValueError(f"obs_max_speed_mps must be >= 0, got {self.obs_max_speed_mps}.")
        if float(self.obs_min_dynamic_speed_mps) < 0.0:
            raise ValueError(f"obs_min_dynamic_speed_mps must be >= 0, got {self.obs_min_dynamic_speed_mps}.")
        if float(self.obs_spawn_clearance_m) < 0.0:
            raise ValueError(f"obs_spawn_clearance_m must be >= 0, got {self.obs_spawn_clearance_m}.")


# ---------------------------------------------------------------------------
# Compact Episode Ring Index Table
# ---------------------------------------------------------------------------


class EpisodePathTable:
    """Fixed-capacity GPU ring buffer mapping ``int32`` episode IDs to SE(2) paths & obstacle tubes.

    Per-row ``ReplayBuffer.extra_state`` stores only ``{"path_episode_id": int32, "path_s_cursor": float32}``
    (``8 B/row`` = ``31.25 MiB`` for ``4096 x 1000``). Default ring storage
    (``capacity_episodes=16384, num_knots=32, max_obstacles=6``) uses ``~12.77 MiB``
    (total ``~44.02 MiB <= 64 MiB``).

    Monotonic episode IDs wrap modulo the largest multiple of ``capacity_episodes``
    ``<= 2^31``, ensuring:
      1. Every assigned ID fits in non-negative ``int32`` (``[0, 2^31 - 1]``), never colliding
         with ``INVALID_EPISODE_ID = -1``.
      2. Consecutive IDs always map to consecutive ring slots across wrap-around, even for
         non-power-of-two ``capacity_episodes``.
      3. Overwritten episodes are reliably detected via :meth:`is_valid`.
    """

    def __init__(
        self,
        capacity_episodes: int = DEFAULT_PATH_TABLE_CAPACITY,
        num_knots: int = DEFAULT_PATH_NUM_KNOTS,
        max_obstacles: int = DEFAULT_OBS_NUM_SLOTS,
        *,
        num_envs: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        cap = int(capacity_episodes)
        knots = int(num_knots)
        max_obs = int(max_obstacles)
        n_envs = int(num_envs)
        if cap <= 0 or cap > _INT32_NONNEG_RANGE:
            raise ValueError(
                f"capacity_episodes must be in [1, {_INT32_NONNEG_RANGE}], got {capacity_episodes}."
            )
        if knots <= 0:
            raise ValueError(f"num_knots must be >= 1, got {num_knots}.")
        if max_obs < 0:
            raise ValueError(f"max_obstacles must be >= 0, got {max_obstacles}.")
        if n_envs < 0:
            raise ValueError(f"num_envs must be >= 0, got {num_envs}.")

        self.capacity_episodes: int = cap
        self.num_knots: int = knots
        self.max_obstacles: int = max_obs
        self.num_envs: int = n_envs
        self.device: torch.device = torch.device(device)
        self._id_modulus: int = (_INT32_NONNEG_RANGE // cap) * cap

        # Ring storage tensors
        self.polylines = torch.zeros((cap, knots, PATH_KNOT_DIM), dtype=torch.float32, device=self.device)
        self.obs_tubes = torch.zeros((cap, max_obs, OBS_TUBE_SLOT_DIM), dtype=torch.float32, device=self.device)
        self.path_length = torch.zeros((cap,), dtype=torch.float32, device=self.device)
        self.path_family = torch.zeros((cap,), dtype=torch.uint8, device=self.device)
        self.slot_episode_id = torch.full((cap,), INVALID_EPISODE_ID, dtype=torch.int32, device=self.device)
        self.next_episode_id = torch.zeros((), dtype=torch.int64, device=self.device)

        # Optional per-env live index tensors (exposed directly as 8 B/row extra_state view)
        if n_envs > 0:
            self.env_episode_id: torch.Tensor | None = torch.full(
                (n_envs,), INVALID_EPISODE_ID, dtype=torch.int32, device=self.device
            )
            self.env_s_cursor: torch.Tensor | None = torch.zeros(
                (n_envs,), dtype=torch.float32, device=self.device
            )
        else:
            self.env_episode_id = None
            self.env_s_cursor = None

    def _stored_tensors(self) -> tuple[torch.Tensor, ...]:
        base = (
            self.polylines,
            self.obs_tubes,
            self.path_length,
            self.path_family,
            self.slot_episode_id,
            self.next_episode_id,
        )
        if self.env_episode_id is not None and self.env_s_cursor is not None:
            return (*base, self.env_episode_id, self.env_s_cursor)
        return base

    def memory_bytes(self) -> int:
        """Return exact byte footprint of all tensors stored in this table."""
        return sum(int(t.numel()) * int(t.element_size()) for t in self._stored_tensors())

    def total_memory_bytes(self, num_envs: int = 4096, replay_capacity: int = 1000) -> int:
        """Return total path memory: ``num_envs * replay_capacity * 8 + memory_bytes()``."""
        return int(num_envs) * int(replay_capacity) * PATH_EXTRA_STATE_BYTES_PER_ROW + self.memory_bytes()

    def to(self, device: torch.device | str) -> EpisodePathTable:
        """Move all stored tensors to ``device`` in place and return ``self``."""
        dev = torch.device(device)
        self.device = dev
        self.polylines = self.polylines.to(dev)
        self.obs_tubes = self.obs_tubes.to(dev)
        self.path_length = self.path_length.to(dev)
        self.path_family = self.path_family.to(dev)
        self.slot_episode_id = self.slot_episode_id.to(dev)
        self.next_episode_id = self.next_episode_id.to(dev)
        if self.env_episode_id is not None:
            self.env_episode_id = self.env_episode_id.to(dev)
        if self.env_s_cursor is not None:
            self.env_s_cursor = self.env_s_cursor.to(dev)
        return self

    def clear(self, *, reset_ids: bool = False) -> None:
        """Invalidate all slots (and per-env index tensors if allocated) without CPU sync."""
        self.slot_episode_id.fill_(INVALID_EPISODE_ID)
        self.polylines.zero_()
        self.obs_tubes.zero_()
        self.path_length.zero_()
        self.path_family.zero_()
        if reset_ids:
            self.next_episode_id.zero_()
        if self.env_episode_id is not None:
            self.env_episode_id.fill_(INVALID_EPISODE_ID)
        if self.env_s_cursor is not None:
            self.env_s_cursor.zero_()

    def slot_of(self, episode_ids: torch.Tensor) -> torch.Tensor:
        """Map ``episode_ids`` to safe in-bounds ring slot indices ``[0, capacity_episodes - 1]``."""
        ids_i64 = episode_ids.to(device=self.device, dtype=torch.int64)
        return torch.remainder(ids_i64.clamp(min=0), self.capacity_episodes)

    def is_valid(self, episode_ids: torch.Tensor) -> torch.Tensor:
        """Return boolean mask of ``episode_ids`` still resident (not empty, invalid, or evicted)."""
        ids_dev = episode_ids.to(device=self.device)
        ids_i64 = ids_dev.to(torch.int64)
        in_range = (ids_i64 >= 0) & (ids_i64 < self._id_modulus)
        slots = torch.remainder(ids_i64.clamp(min=0), self.capacity_episodes)
        return in_range & (self.slot_episode_id[slots] == ids_i64.clamp(0, self._id_modulus - 1).to(torch.int32))

    def extra_state_index_view(self, env_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Return the compact 2-key (``8 B/row``) dict for ``ReplayBuffer.extra_state``.

        Keys:
          * ``"path_episode_id"``: ``torch.int32`` shape ``(E,)`` (``4 B/row``)
          * ``"path_s_cursor"``: ``torch.float32`` shape ``(E,)`` (``4 B/row``)
        """
        if self.env_episode_id is None or self.env_s_cursor is None:
            raise RuntimeError(
                "EpisodePathTable was constructed with num_envs=0; pass num_envs > 0 to use extra_state_index_view()."
            )
        if env_ids is None:
            return {
                "path_episode_id": self.env_episode_id,
                "path_s_cursor": self.env_s_cursor,
            }
        idx = env_ids.to(device=self.device, dtype=torch.long)
        return {
            "path_episode_id": self.env_episode_id[idx],
            "path_s_cursor": self.env_s_cursor[idx],
        }

    @torch.no_grad()
    def allocate_and_write(
        self,
        env_ids: torch.Tensor | None,
        polylines: torch.Tensor,
        obs_tubes: torch.Tensor | None = None,
        path_family: torch.Tensor | None = None,
        path_length: torch.Tensor | None = None,
        *,
        initial_s_cursor: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        """Allocate new monotonic ``int32`` episode IDs and write batch into the ring table.

        Fully vectorized with zero GPU->CPU synchronization. When ``B > capacity_episodes``
        in a single call, only the latest ``capacity_episodes`` entries are scattered into the
        ring (avoiding duplicate-slot CUDA write races) while all ``B`` assigned IDs are
        returned (the earlier ``B - capacity_episodes`` IDs immediately report ``is_valid=False``).

        Args:
            env_ids: Optional 1-D env indices ``(B,)`` to update ``env_episode_id`` and
                ``env_s_cursor`` (requires ``num_envs > 0``). Pass ``None`` for standalone writes.
            polylines: ``(B, K, 5)`` float32 ``[x, y, psi, v_ref, s]``.
            obs_tubes: Optional ``(B, M, 7)`` float32 ``[cx0, cy0, vx, vy, r0, sigma_v, valid_mask]``
                with ``M <= max_obstacles`` (zero-padded if ``M < max_obstacles``).
            path_family: Optional ``(B,)`` integer family IDs (defaults to ``PATH_STRAIGHT``).
            path_length: Optional ``(B,)`` float32 total progress lengths (defaults to
                ``polylines[:, -1, 4] - polylines[:, 0, 4]``).
            initial_s_cursor: Initial ``env_s_cursor`` value when ``env_ids`` is provided.

        Returns:
            ``episode_ids``: ``(B,)`` ``torch.int32`` on ``self.device``.
        """
        if polylines.ndim != 3 or polylines.shape[1] != self.num_knots or polylines.shape[2] != PATH_KNOT_DIM:
            raise ValueError(
                f"Expected polylines with shape (B, {self.num_knots}, {PATH_KNOT_DIM}), "
                f"got {tuple(polylines.shape)}."
            )
        batch = int(polylines.shape[0])
        if env_ids is not None:
            if self.env_episode_id is None or self.env_s_cursor is None:
                raise ValueError(
                    "Cannot pass env_ids to EpisodePathTable constructed with num_envs=0."
                )
            if env_ids.ndim != 1 or int(env_ids.shape[0]) != batch:
                raise ValueError(
                    f"Expected env_ids with shape ({batch},), got {tuple(env_ids.shape)}."
                )

        if batch == 0:
            return torch.empty((0,), dtype=torch.int32, device=self.device)

        poly = polylines.to(device=self.device, dtype=torch.float32)

        if obs_tubes is None:
            tubes = torch.zeros((batch, self.max_obstacles, OBS_TUBE_SLOT_DIM), dtype=torch.float32, device=self.device)
        else:
            if obs_tubes.ndim != 3 or int(obs_tubes.shape[0]) != batch or int(obs_tubes.shape[2]) != OBS_TUBE_SLOT_DIM:
                raise ValueError(
                    f"Expected obs_tubes with shape ({batch}, M, {OBS_TUBE_SLOT_DIM}), "
                    f"got {tuple(obs_tubes.shape)}."
                )
            m_in = int(obs_tubes.shape[1])
            if m_in > self.max_obstacles:
                raise ValueError(
                    f"obs_tubes has {m_in} slots, exceeding max_obstacles={self.max_obstacles}."
                )
            tubes_in = obs_tubes.to(device=self.device, dtype=torch.float32)
            if m_in == self.max_obstacles:
                tubes = tubes_in
            else:
                tubes = torch.zeros(
                    (batch, self.max_obstacles, OBS_TUBE_SLOT_DIM), dtype=torch.float32, device=self.device
                )
                tubes[:, :m_in, :] = tubes_in

        if path_family is None:
            fam = torch.zeros((batch,), dtype=torch.uint8, device=self.device)
        else:
            if path_family.ndim != 1 or int(path_family.shape[0]) != batch:
                raise ValueError(
                    f"Expected path_family with shape ({batch},), got {tuple(path_family.shape)}."
                )
            fam = path_family.to(device=self.device, dtype=torch.uint8)

        if path_length is None:
            plen = (poly[:, -1, 4] - poly[:, 0, 4]).clamp(min=0.0)
        else:
            if path_length.ndim != 1 or int(path_length.shape[0]) != batch:
                raise ValueError(
                    f"Expected path_length with shape ({batch},), got {tuple(path_length.shape)}."
                )
            plen = path_length.to(device=self.device, dtype=torch.float32)

        offsets = torch.arange(batch, dtype=torch.int64, device=self.device)
        ep_ids_i64 = torch.remainder(self.next_episode_id + offsets, self._id_modulus)
        ep_ids = ep_ids_i64.to(torch.int32)
        self.next_episode_id.copy_(torch.remainder(self.next_episode_id + batch, self._id_modulus))

        if batch > self.capacity_episodes:
            start = batch - self.capacity_episodes
            w_ids_i64 = ep_ids_i64[start:]
            w_ids = ep_ids[start:]
            w_poly = poly[start:]
            w_tubes = tubes[start:]
            w_fam = fam[start:]
            w_plen = plen[start:]
        else:
            w_ids_i64 = ep_ids_i64
            w_ids = ep_ids
            w_poly = poly
            w_tubes = tubes
            w_fam = fam
            w_plen = plen

        slots = torch.remainder(w_ids_i64, self.capacity_episodes)
        self.polylines[slots] = w_poly
        self.obs_tubes[slots] = w_tubes
        self.path_family[slots] = w_fam
        self.path_length[slots] = w_plen
        self.slot_episode_id[slots] = w_ids

        if env_ids is not None:
            assert self.env_episode_id is not None and self.env_s_cursor is not None
            idx = env_ids.to(device=self.device, dtype=torch.long)
            self.env_episode_id[idx] = ep_ids
            if isinstance(initial_s_cursor, torch.Tensor):
                s_init = initial_s_cursor.to(device=self.device, dtype=torch.float32)
                if s_init.ndim == 0:
                    self.env_s_cursor[idx] = s_init.expand(batch)
                elif s_init.ndim == 1 and int(s_init.shape[0]) == batch:
                    self.env_s_cursor[idx] = s_init
                else:
                    raise ValueError(
                        f"Expected initial_s_cursor scalar or shape ({batch},), got {tuple(s_init.shape)}."
                    )
            else:
                val = float(initial_s_cursor)
                s_init = (
                    torch.zeros((batch,), dtype=torch.float32, device=self.device)
                    if val == 0.0
                    else torch.full((batch,), val, dtype=torch.float32, device=self.device)
                )
                self.env_s_cursor[idx] = s_init

        return ep_ids

    def get_episode_path_np(self, episode_id: int) -> SE2Path:
        """Extract a single resident episode as a pure-NumPy :class:`SE2Path` (CPU helper)."""
        ep = int(episode_id)
        if ep < 0 or ep >= self._id_modulus:
            raise KeyError(f"Episode ID {ep} is out of valid range [0, {self._id_modulus - 1}].")
        slot = ep % self.capacity_episodes
        if int(self.slot_episode_id[slot].item()) != ep:
            raise KeyError(f"Episode ID {ep} is not resident in EpisodePathTable (empty or evicted).")
        poly_np = self.polylines[slot].detach().cpu().numpy()
        return SE2Path(
            xy=poly_np[:, 0:2],
            psi=poly_np[:, 2],
            v_ref=poly_np[:, 3],
            s=poly_np[:, 4],
        )

    def get_episode_obstacles_np(
        self, episode_id: int, *, t0: float = 0.0
    ) -> list[DynamicObstacleTube]:
        """Extract a single resident episode's valid obstacles as :class:`DynamicObstacleTube` list."""
        ep = int(episode_id)
        if ep < 0 or ep >= self._id_modulus:
            raise KeyError(f"Episode ID {ep} is out of valid range [0, {self._id_modulus - 1}].")
        slot = ep % self.capacity_episodes
        if int(self.slot_episode_id[slot].item()) != ep:
            raise KeyError(f"Episode ID {ep} is not resident in EpisodePathTable (empty or evicted).")
        tubes_np = self.obs_tubes[slot].detach().cpu().numpy()
        out: list[DynamicObstacleTube] = []
        for i in range(tubes_np.shape[0]):
            if tubes_np[i, 6] > 0.5:
                out.append(
                    DynamicObstacleTube(
                        pos_xy=tubes_np[i, 0:2],
                        vel_xy=tubes_np[i, 2:4],
                        radius=float(tubes_np[i, 4]),
                        sigma_v=float(tubes_np[i, 5]),
                        t0=float(t0),
                        obs_id=i,
                    )
                )
        return out

    def state_dict(self) -> dict[str, Any]:
        """Return a serializable checkpoint dictionary."""
        sd: dict[str, Any] = {
            "capacity_episodes": self.capacity_episodes,
            "num_knots": self.num_knots,
            "max_obstacles": self.max_obstacles,
            "num_envs": self.num_envs,
            "polylines": self.polylines.clone(),
            "obs_tubes": self.obs_tubes.clone(),
            "path_length": self.path_length.clone(),
            "path_family": self.path_family.clone(),
            "slot_episode_id": self.slot_episode_id.clone(),
            "next_episode_id": self.next_episode_id.clone(),
        }
        if self.env_episode_id is not None and self.env_s_cursor is not None:
            sd["env_episode_id"] = self.env_episode_id.clone()
            sd["env_s_cursor"] = self.env_s_cursor.clone()
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore tensors from a :meth:`state_dict` snapshot (validating dimensions)."""
        for key, expected in (
            ("capacity_episodes", self.capacity_episodes),
            ("num_knots", self.num_knots),
            ("max_obstacles", self.max_obstacles),
        ):
            if key in state_dict and int(state_dict[key]) != expected:
                raise ValueError(
                    f"EpisodePathTable {key} mismatch: expected {expected}, got {state_dict[key]}."
                )
        self.polylines.copy_(state_dict["polylines"].to(device=self.device, dtype=torch.float32))
        self.obs_tubes.copy_(state_dict["obs_tubes"].to(device=self.device, dtype=torch.float32))
        self.path_length.copy_(state_dict["path_length"].to(device=self.device, dtype=torch.float32))
        self.path_family.copy_(state_dict["path_family"].to(device=self.device, dtype=torch.uint8))
        self.slot_episode_id.copy_(state_dict["slot_episode_id"].to(device=self.device, dtype=torch.int32))
        self.next_episode_id.copy_(
            torch.remainder(state_dict["next_episode_id"].to(device=self.device, dtype=torch.int64), self._id_modulus)
        )
        if self.env_episode_id is not None and "env_episode_id" in state_dict:
            self.env_episode_id.copy_(state_dict["env_episode_id"].to(device=self.device, dtype=torch.int32))
        if self.env_s_cursor is not None and "env_s_cursor" in state_dict:
            self.env_s_cursor.copy_(state_dict["env_s_cursor"].to(device=self.device, dtype=torch.float32))


# ---------------------------------------------------------------------------
# GPU-Batched Random SE(2) Path & Dynamic Obstacle Generator
# ---------------------------------------------------------------------------


class RandomPathGenerator:
    """Vectorized PyTorch generator for 8 decoupled SE(2) path families + 2D obstacle tubes.

    Owns (or wraps) an :class:`EpisodePathTable`. All sampling, resampling, obstacle encoding,
    and cursor-advancement methods run identically on CPU and CUDA without GPU->CPU syncs,
    and match :mod:`supermimic.planner.path_utils` within ``< 1e-5`` in ``float32``.
    """

    def __init__(
        self,
        num_envs: int = 0,
        cfg: PathGeneratorCfg | None = None,
        *,
        table: EpisodePathTable | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg: PathGeneratorCfg = PathGeneratorCfg() if cfg is None else cfg
        if table is not None:
            if table.num_knots != self.cfg.num_knots or table.max_obstacles != self.cfg.max_obstacles:
                raise ValueError(
                    "Provided table dimensions "
                    f"(num_knots={table.num_knots}, max_obstacles={table.max_obstacles}) "
                    "do not match cfg "
                    f"(num_knots={self.cfg.num_knots}, max_obstacles={self.cfg.max_obstacles})."
                )
            if int(num_envs) > 0 and table.num_envs != int(num_envs):
                raise ValueError(
                    f"Provided table.num_envs={table.num_envs} does not match num_envs={num_envs}."
                )
            self.table = table
            self.device = table.device
        else:
            self.device = torch.device(device)
            self.table = EpisodePathTable(
                capacity_episodes=self.cfg.capacity_episodes,
                num_knots=self.cfg.num_knots,
                max_obstacles=self.cfg.max_obstacles,
                num_envs=int(num_envs),
                device=self.device,
            )

        w = torch.tensor(self.cfg.family_weights, dtype=torch.float32, device=self.device)
        self._family_probs = w / w.sum()
        self._u_grid = torch.linspace(0.0, 1.0, self.cfg.num_knots, dtype=torch.float32, device=self.device)

    @property
    def num_envs(self) -> int:
        return self.table.num_envs

    def to(self, device: torch.device | str) -> RandomPathGenerator:
        """Move generator buffers and underlying :class:`EpisodePathTable` to ``device``."""
        dev = torch.device(device)
        self.device = dev
        self.table.to(dev)
        self._family_probs = self._family_probs.to(dev)
        self._u_grid = self._u_grid.to(dev)
        return self

    def is_valid(self, episode_ids: torch.Tensor) -> torch.Tensor:
        """Return boolean mask of still-resident episode IDs."""
        return self.table.is_valid(episode_ids)

    def extra_state_index_view(self, env_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Return the compact ``8 B/row`` dict ``{"path_episode_id", "path_s_cursor"}``."""
        return self.table.extra_state_index_view(env_ids)

    def get_episode_path_np(self, episode_id: int) -> SE2Path:
        """Extract a single episode path as pure-NumPy :class:`SE2Path`."""
        return self.table.get_episode_path_np(episode_id)

    def get_episode_obstacles_np(
        self, episode_id: int, *, t0: float = 0.0
    ) -> list[DynamicObstacleTube]:
        """Extract a single episode's valid obstacles as ``list[DynamicObstacleTube]``."""
        return self.table.get_episode_obstacles_np(episode_id, t0=t0)

    @torch.no_grad()
    def sample_episodes(
        self,
        env_ids: torch.Tensor | None,
        start_xy: torch.Tensor,
        start_psi: torch.Tensor,
        *,
        family_ids: int | torch.Tensor | None = None,
        difficulty: float = 1.0,
        obstacle_prob: float | None = None,
        blocking_prob: float | None = None,
        dynamic_frac: float | None = None,
        family_weights: tuple[float, ...] | list[float] | torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate random SE(2) paths & obstacle tubes rooted at ``(start_xy, start_psi)``.

        Args:
            env_ids: Optional 1-D env indices ``(B,)`` to update ``table.env_episode_id``
                and reset ``table.env_s_cursor`` to ``0.0``. Pass ``None`` for standalone allocation.
            start_xy: ``(B, 2)`` or ``(B, 3)`` world start positions in meters.
            start_psi: ``(B,)`` world start heading yaw in radians.
            family_ids: Optional scalar int or ``(B,)`` tensor of :class:`PathFamily` IDs ``[0..7]``.
            difficulty: Curriculum difficulty scalar in ``[0.0, 1.0]`` (scales curvature,
                speed, obstacle count/speed, and default ``obstacle_prob`` when omitted).
            obstacle_prob: Explicit per-episode probability of spawning ``>= 1`` obstacle.
                If ``None``, uses ``cfg.obstacle_prob * difficulty``.
            blocking_prob: Explicit probability that slot 0 blocks the path mid-segment on
                moving episodes with obstacles (defaults to ``cfg.blocking_prob``).
            dynamic_frac: Explicit fraction of spawned obstacles with non-zero velocity
                (defaults to ``cfg.dynamic_frac``).
            family_weights: Optional 8-element sampling weights overriding ``cfg.family_weights``.
            generator: Optional ``torch.Generator`` (on ``self.device``) for reproducibility.

        Returns:
            ``episode_ids``: ``(B,)`` ``torch.int32`` assigned by ``self.table``.
        """
        if start_xy.ndim != 2 or start_xy.shape[1] not in (2, 3):
            raise ValueError(f"Expected start_xy with shape (B, 2) or (B, 3), got {tuple(start_xy.shape)}.")
        batch = int(start_xy.shape[0])
        if start_psi.ndim != 1 or int(start_psi.shape[0]) != batch:
            raise ValueError(f"Expected start_psi with shape ({batch},), got {tuple(start_psi.shape)}.")
        if env_ids is not None and (env_ids.ndim != 1 or int(env_ids.shape[0]) != batch):
            raise ValueError(f"Expected env_ids with shape ({batch},), got {tuple(env_ids.shape)}.")

        if batch == 0:
            return torch.empty((0,), dtype=torch.int32, device=self.device)

        cfg = self.cfg
        dev = self.device
        k = cfg.num_knots
        diff = float(max(0.0, min(1.0, difficulty)))
        curv_scale = 0.4 + 0.6 * diff
        speed_scale = 0.55 + 0.45 * diff
        obs_speed_scale = 0.30 + 0.70 * diff

        s_xy = start_xy[:, :2].to(device=dev, dtype=torch.float32)
        s_psi = start_psi.to(device=dev, dtype=torch.float32)
        u = self._u_grid.unsqueeze(0)  # (1, K)

        # Resolve path family IDs (zero GPU->CPU sync)
        if family_ids is None:
            if family_weights is None:
                probs = self._family_probs
            else:
                fw = torch.as_tensor(family_weights, dtype=torch.float32, device=dev)
                if fw.ndim != 1 or int(fw.shape[0]) != NUM_PATH_FAMILIES:
                    raise ValueError(
                        f"family_weights must have shape ({NUM_PATH_FAMILIES},), got {tuple(fw.shape)}."
                    )
                probs = fw.clamp(min=0.0)
                probs = probs / probs.sum().clamp(min=1e-12)
            fam = torch.multinomial(probs, batch, replacement=True, generator=generator)
        elif isinstance(family_ids, int):
            if family_ids < 0 or family_ids >= NUM_PATH_FAMILIES:
                raise ValueError(f"family_ids must be in [0, {NUM_PATH_FAMILIES - 1}], got {family_ids}.")
            fam = torch.full((batch,), family_ids, dtype=torch.long, device=dev)
        else:
            ft = family_ids.to(device=dev, dtype=torch.long)
            if ft.ndim == 0:
                fam = ft.expand(batch).clone().clamp(0, NUM_PATH_FAMILIES - 1)
            elif ft.ndim == 1 and int(ft.shape[0]) == batch:
                fam = ft.clamp(0, NUM_PATH_FAMILIES - 1)
            else:
                raise ValueError(f"Expected family_ids scalar or shape ({batch},), got {tuple(ft.shape)}.")

        # Shared random draws in local start frame (robot starts at (0, 0), heading 0)
        len_std = _sample_uniform((batch, 1), *cfg.length_range_m, device=dev, generator=generator)
        len_ts = _sample_uniform((batch, 1), *cfg.terminal_stop_length_range_m, device=dev, generator=generator)
        len_st = _sample_uniform((batch, 1), *cfg.strafe_length_range_m, device=dev, generator=generator)
        len_bw = _sample_uniform((batch, 1), *cfg.backward_length_range_m, device=dev, generator=generator)

        v_cruise = _sample_uniform((batch, 1), *cfg.cruise_speed_range_mps, device=dev, generator=generator) * speed_scale
        v_strafe = _sample_uniform((batch, 1), *cfg.strafe_speed_range_mps, device=dev, generator=generator) * speed_scale
        v_bwd = _sample_uniform((batch, 1), *cfg.backward_speed_range_mps, device=dev, generator=generator) * speed_scale

        sign_main = _sample_sign((batch, 1), device=dev, generator=generator)

        # 0) STRAIGHT: heading aligned with tangent (+x)
        x_str = u * len_std
        y_str = torch.zeros_like(x_str)
        psi_str = torch.zeros_like(x_str)
        v_str = v_cruise.expand(batch, k)

        # 1) ARC: constant curvature turn (left/right), heading aligned with tangent
        kappa_mag = _sample_uniform(
            (batch, 1), *cfg.arc_curvature_range_rad_per_m, device=dev, generator=generator
        ) * curv_scale
        max_kappa_arc = (1.2 * math.pi) / len_std.clamp(min=0.1)
        kappa_arc = sign_main * torch.minimum(kappa_mag, max_kappa_arc)
        safe_ka = torch.where(kappa_arc.abs() > 1e-4, kappa_arc, torch.ones_like(kappa_arc))
        su_std = u * len_std
        th_arc = kappa_arc * su_std
        x_arc = torch.where(kappa_arc.abs() > 1e-4, torch.sin(th_arc) / safe_ka, su_std)
        y_arc = torch.where(kappa_arc.abs() > 1e-4, (1.0 - torch.cos(th_arc)) / safe_ka, torch.zeros_like(su_std))
        psi_arc = th_arc
        v_arc = v_cruise.expand(batch, k)

        # 2) S_CURVE: C^1 opposing-curvature double arc (+kappa on [0, L/2], -kappa on [L/2, L])
        amp = _sample_uniform(
            (batch, 1), *cfg.s_curve_amplitude_range_m, device=dev, generator=generator
        ) * curv_scale
        phi_half = (2.0 * amp / len_std.clamp(min=0.1)).clamp(min=max(0.15, 0.25 * curv_scale), max=1.25)
        kappa_sc = sign_main * (2.0 * phi_half / len_std.clamp(min=0.1))
        safe_ksc = torch.where(kappa_sc.abs() > 1e-4, kappa_sc, torch.ones_like(kappa_sc))
        th_m = sign_main * phi_half
        x_m = torch.sin(th_m) / safe_ksc
        y_m = (1.0 - torch.cos(th_m)) / safe_ksc
        first_half = u <= 0.5
        th_sc1 = kappa_sc * su_std
        th_sc2 = kappa_sc * (len_std - su_std)
        th_sc = torch.where(first_half, th_sc1, th_sc2)
        x_sc = torch.where(
            first_half,
            torch.sin(th_sc1) / safe_ksc,
            x_m + (torch.sin(th_m) - torch.sin(th_sc2)) / safe_ksc,
        )
        y_sc = torch.where(
            first_half,
            (1.0 - torch.cos(th_sc1)) / safe_ksc,
            y_m + (torch.cos(th_sc2) - torch.cos(th_m)) / safe_ksc,
        )
        psi_sc = th_sc
        v_sc = v_cruise.expand(batch, k)

        # 3) STRAFE: pure lateral motion along +-y, heading fixed at 0 (psi = theta -+ pi/2)
        x_stf = torch.zeros((batch, k), dtype=torch.float32, device=dev)
        y_stf = sign_main * (u * len_st)
        psi_stf = torch.zeros_like(x_stf)
        v_stf = v_strafe.expand(batch, k)

        # 4) BACKWARD: backward motion along -x, heading fixed at 0 (psi = theta + pi)
        x_bwd = -(u * len_bw)
        y_bwd = torch.zeros_like(x_bwd)
        psi_bwd = torch.zeros_like(x_bwd)
        v_bwd_k = v_bwd.expand(batch, k)

        # 5) INPLACE_TURN: constant (0, 0), heading rotates smoothly over +-[0.5, pi] rad
        dpsi_mag = _sample_uniform(
            (batch, 1), *cfg.inplace_turn_angle_range_rad, device=dev, generator=generator
        )
        dpsi_total = sign_main * dpsi_mag
        x_inp = torch.zeros((batch, k), dtype=torch.float32, device=dev)
        y_inp = torch.zeros_like(x_inp)
        psi_inp = u * dpsi_total
        v_inp = torch.zeros_like(x_inp)

        # Gentle arc helper shared by MID_STOP and TERMINAL_STOP (50% straight, 50% gentle curve)
        use_curve_ms = torch.rand((batch, 1), device=dev, generator=generator) < 0.5
        k_ms_raw = _sample_uniform((batch, 1), 0.08, 0.35, device=dev, generator=generator) * curv_scale
        k_ms_raw = torch.minimum(k_ms_raw, (0.75 * math.pi) / len_std.clamp(min=0.1))
        k_ms = torch.where(use_curve_ms, sign_main * k_ms_raw, torch.zeros_like(k_ms_raw))
        safe_kms = torch.where(k_ms.abs() > 1e-4, k_ms, torch.ones_like(k_ms))
        th_ms = k_ms * su_std
        x_ms = torch.where(k_ms.abs() > 1e-4, torch.sin(th_ms) / safe_kms, su_std)
        y_ms = torch.where(k_ms.abs() > 1e-4, (1.0 - torch.cos(th_ms)) / safe_kms, torch.zeros_like(su_std))
        psi_ms = th_ms

        # 6) MID_STOP speed profile: smooth cosine ramp down to exact 0.0 plateau, optional resume
        stop_c = _sample_uniform((batch, 1), *cfg.mid_stop_frac_range, device=dev, generator=generator)
        half_w = 0.5 * float(cfg.mid_stop_width_frac)
        ramp_w = max(1e-3, float(cfg.mid_stop_ramp_frac))
        resume = (torch.rand((batch, 1), device=dev, generator=generator) < float(cfg.mid_stop_resume_prob)).to(
            torch.float32
        )
        frac_pre = ((stop_c - half_w - u) / ramp_w).clamp(0.0, 1.0)
        gain_pre = 0.5 * (1.0 - torch.cos(math.pi * frac_pre))
        frac_post = ((u - (stop_c + half_w)) / ramp_w).clamp(0.0, 1.0)
        gain_post = 0.5 * (1.0 - torch.cos(math.pi * frac_post)) * resume
        in_plateau = (u >= (stop_c - half_w)) & (u <= (stop_c + half_w))
        gain_ms = torch.where(u < stop_c, gain_pre, gain_post)
        gain_ms = torch.where(in_plateau, torch.zeros_like(gain_ms), gain_ms)
        # Guarantee at least one exact 0.0 interior knot even for tiny num_knots
        closest_stop_idx = torch.argmin((u - stop_c).abs(), dim=1, keepdim=True).clamp(1, k - 2)
        gain_ms = gain_ms.scatter(1, closest_stop_idx, 0.0)
        v_ms = v_cruise * gain_ms

        # 7) TERMINAL_STOP: length in terminal_stop_length_range_m, smooth decel to exact 0.0 at end
        use_curve_ts = torch.rand((batch, 1), device=dev, generator=generator) < 0.5
        k_ts_raw = _sample_uniform((batch, 1), 0.08, 0.35, device=dev, generator=generator) * curv_scale
        k_ts_raw = torch.minimum(k_ts_raw, (0.75 * math.pi) / len_ts.clamp(min=0.1))
        k_ts = torch.where(use_curve_ts, sign_main * k_ts_raw, torch.zeros_like(k_ts_raw))
        safe_kts = torch.where(k_ts.abs() > 1e-4, k_ts, torch.ones_like(k_ts))
        su_ts = u * len_ts
        th_ts = k_ts * su_ts
        x_ts = torch.where(k_ts.abs() > 1e-4, torch.sin(th_ts) / safe_kts, su_ts)
        y_ts = torch.where(k_ts.abs() > 1e-4, (1.0 - torch.cos(th_ts)) / safe_kts, torch.zeros_like(su_ts))
        psi_ts = th_ts
        decel_frac = _sample_uniform((batch, 1), *cfg.terminal_decel_frac_range, device=dev, generator=generator)
        rem_ts = ((1.0 - u) / decel_frac.clamp(min=1e-3)).clamp(0.0, 1.0)
        gain_ts = 0.5 * (1.0 - torch.cos(math.pi * rem_ts))
        v_ts = v_cruise * gain_ts
        v_ts[:, -1] = 0.0

        # Select per-episode family via vectorized gather across the 8 stacks
        x_all = torch.stack([x_str, x_arc, x_sc, x_stf, x_bwd, x_inp, x_ms, x_ts], dim=1)  # (B, 8, K)
        y_all = torch.stack([y_str, y_arc, y_sc, y_stf, y_bwd, y_inp, y_ms, y_ts], dim=1)
        psi_all = torch.stack([psi_str, psi_arc, psi_sc, psi_stf, psi_bwd, psi_inp, psi_ms, psi_ts], dim=1)
        v_all = torch.stack([v_str, v_arc, v_sc, v_stf, v_bwd_k, v_inp, v_ms, v_ts], dim=1)

        fam_idx = fam.view(batch, 1, 1).expand(batch, 1, k)
        x_loc = torch.gather(x_all, 1, fam_idx).squeeze(1)
        y_loc = torch.gather(y_all, 1, fam_idx).squeeze(1)
        psi_loc = torch.gather(psi_all, 1, fam_idx).squeeze(1)
        v_ref = torch.gather(v_all, 1, fam_idx).squeeze(1)

        is_inplace = fam == PATH_INPLACE_TURN

        # Transform polylines from local start frame into world frame
        c_s = torch.cos(s_psi).unsqueeze(1)
        s_s = torch.sin(s_psi).unsqueeze(1)
        x_w = s_xy[:, 0:1] + c_s * x_loc - s_s * y_loc
        y_w = s_xy[:, 1:2] + s_s * x_loc + c_s * y_loc
        # Keep stationary turn knots bit-exact at start_xy
        x_w = torch.where(is_inplace.unsqueeze(1), s_xy[:, 0:1].expand(batch, k), x_w)
        y_w = torch.where(is_inplace.unsqueeze(1), s_xy[:, 1:2].expand(batch, k), y_w)
        psi_w = _wrap_to_pi_torch(s_psi.unsqueeze(1) + psi_loc)

        # Cumulative progress s: discretized chord arc length for moving families,
        # virtual yaw progress |dpsi| * yaw_progress_scale for inplace_turn.
        s_spatial = torch.zeros((batch, k), dtype=torch.float32, device=dev)
        seg_len = torch.hypot(x_w[:, 1:] - x_w[:, :-1], y_w[:, 1:] - y_w[:, :-1])
        s_spatial[:, 1:] = torch.cumsum(seg_len, dim=1)
        s_inplace = u * (dpsi_mag * float(cfg.yaw_progress_scale))
        s_prog = torch.where(is_inplace.unsqueeze(1), s_inplace, s_spatial)

        polylines = torch.stack([x_w, y_w, psi_w, v_ref, s_prog], dim=-1)  # (B, K, 5)
        path_length = s_prog[:, -1]

        # Sample 2D static & dynamic obstacle tubes in local start frame, then rotate to world
        obs_p = float(cfg.obstacle_prob) * diff if obstacle_prob is None else float(obstacle_prob)
        obs_p = max(0.0, min(1.0, obs_p))
        block_p = float(cfg.blocking_prob) if blocking_prob is None else float(blocking_prob)
        block_p = max(0.0, min(1.0, block_p))
        dyn_f = float(cfg.dynamic_frac) if dynamic_frac is None else float(dynamic_frac)
        dyn_f = max(0.0, min(1.0, dyn_f))

        obs_tubes = self._sample_obstacles_world(
            x_loc=x_loc,
            y_loc=y_loc,
            is_inplace=is_inplace,
            start_xy=s_xy,
            c_start=c_s,
            s_start=s_s,
            obstacle_prob=obs_p,
            blocking_prob=block_p,
            dynamic_frac=dyn_f,
            difficulty=diff,
            obs_speed_scale=obs_speed_scale,
            generator=generator,
        )

        return self.table.allocate_and_write(
            env_ids,
            polylines,
            obs_tubes=obs_tubes,
            path_family=fam.to(torch.uint8),
            path_length=path_length,
            initial_s_cursor=0.0,
        )

    def _sample_obstacles_world(
        self,
        *,
        x_loc: torch.Tensor,
        y_loc: torch.Tensor,
        is_inplace: torch.Tensor,
        start_xy: torch.Tensor,
        c_start: torch.Tensor,
        s_start: torch.Tensor,
        obstacle_prob: float,
        blocking_prob: float,
        dynamic_frac: float,
        difficulty: float,
        obs_speed_scale: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        batch, k = x_loc.shape
        m = self.cfg.max_obstacles
        dev = self.device
        if m == 0 or obstacle_prob <= 0.0:
            return torch.zeros((batch, m, OBS_TUBE_SLOT_DIM), dtype=torch.float32, device=dev)

        cfg = self.cfg
        has_obs = torch.rand((batch,), device=dev, generator=generator) < obstacle_prob
        max_active = max(1, min(m, math.ceil(max(difficulty, 1e-6) * m)))
        num_obs = torch.randint(1, max_active + 1, (batch,), device=dev, generator=generator)
        slot_idx = torch.arange(m, device=dev).unsqueeze(0)  # (1, M)
        active = has_obs.unsqueeze(1) & (slot_idx < num_obs.unsqueeze(1))

        # Radii
        r0 = _sample_uniform((batch, m), *cfg.obs_radius_range_m, device=dev, generator=generator)

        # Ambient corridor placements anchored around random knots (or ring around origin for inplace_turn)
        frac_amb = _sample_uniform((batch, m), 0.20, 0.95, device=dev, generator=generator)
        k_amb = torch.round(frac_amb * (k - 1)).to(torch.long).clamp(1, k - 1)
        px_a = torch.gather(x_loc, 1, k_amb)
        py_a = torch.gather(y_loc, 1, k_amb)
        px_prev = torch.gather(x_loc, 1, k_amb - 1)
        py_prev = torch.gather(y_loc, 1, k_amb - 1)
        tx = px_a - px_prev
        ty = py_a - py_prev
        tnorm = torch.hypot(tx, ty)
        safe_tn = torch.where(tnorm > 1e-6, tnorm, torch.ones_like(tnorm))
        ux = torch.where(tnorm > 1e-6, tx / safe_tn, torch.ones_like(tx))
        uy = torch.where(tnorm > 1e-6, ty / safe_tn, torch.zeros_like(ty))
        nx, ny = -uy, ux

        lat_sign = _sample_sign((batch, m), device=dev, generator=generator)
        lat_mag = _sample_uniform((batch, m), *cfg.ambient_lateral_range_m, device=dev, generator=generator)
        cx_amb = px_a + lat_sign * lat_mag * nx
        cy_amb = py_a + lat_sign * lat_mag * ny

        # For stationary inplace_turn episodes, scatter obstacles on an annulus around the origin
        ang_ring = _sample_uniform((batch, m), -math.pi, math.pi, device=dev, generator=generator)
        rad_ring = r0 + float(cfg.obs_spawn_clearance_m) + _sample_uniform(
            (batch, m), 0.15, 2.0, device=dev, generator=generator
        )
        cx_loc = torch.where(is_inplace.unsqueeze(1), rad_ring * torch.cos(ang_ring), cx_amb)
        cy_loc = torch.where(is_inplace.unsqueeze(1), rad_ring * torch.sin(ang_ring), cy_amb)

        # Blocking obstacle branch on slot 0 (moving episodes only) to induce left/right detour multimodality
        is_blocking = has_obs & (~is_inplace) & (
            torch.rand((batch,), device=dev, generator=generator) < blocking_prob
        )
        frac_blk = _sample_uniform((batch,), *cfg.blocking_path_frac_range, device=dev, generator=generator)
        k_mid = torch.round(frac_blk * (k - 1)).to(torch.long).clamp(1, k - 1)
        min_center_dist_0 = r0[:, 0] + float(cfg.obs_spawn_clearance_m) + 0.05
        knot_dist = torch.hypot(x_loc, y_loc)
        safe_knots = knot_dist >= min_center_dist_0.unsqueeze(1)
        has_safe_knot = safe_knots.any(dim=1)
        first_safe_k = safe_knots.to(torch.int64).argmax(dim=1).clamp(1, k - 1)
        k_blk = torch.where(has_safe_knot, torch.maximum(k_mid, first_safe_k), torch.full_like(k_mid, k - 1))

        px_b = torch.gather(x_loc, 1, k_blk.unsqueeze(1)).squeeze(1)
        py_b = torch.gather(y_loc, 1, k_blk.unsqueeze(1)).squeeze(1)
        px_bp = torch.gather(x_loc, 1, (k_blk - 1).unsqueeze(1)).squeeze(1)
        py_bp = torch.gather(y_loc, 1, (k_blk - 1).unsqueeze(1)).squeeze(1)
        tbx = px_b - px_bp
        tby = py_b - py_bp
        tbn = torch.hypot(tbx, tby)
        safe_tbn = torch.where(tbn > 1e-6, tbn, torch.ones_like(tbn))
        ubx = torch.where(tbn > 1e-6, tbx / safe_tbn, torch.ones_like(tbx))
        uby = torch.where(tbn > 1e-6, tby / safe_tbn, torch.zeros_like(tby))
        nbx, nby = -uby, ubx

        lat_blk = _sample_uniform(
            (batch,), -cfg.blocking_lateral_offset_m, cfg.blocking_lateral_offset_m, device=dev, generator=generator
        )
        cx_blk = px_b + lat_blk * nbx
        cy_blk = py_b + lat_blk * nby

        cx_loc[:, 0] = torch.where(is_blocking, cx_blk, cx_loc[:, 0])
        cy_loc[:, 0] = torch.where(is_blocking, cy_blk, cy_loc[:, 0])

        # Unconditional spawn safety clearance guard: ||c0 - start_xy||_2 - r0 >= obs_spawn_clearance_m
        min_center = r0 + float(cfg.obs_spawn_clearance_m)
        cdist = torch.hypot(cx_loc, cy_loc)
        too_close = cdist < min_center
        safe_cd = torch.where(cdist > 1e-6, cdist, torch.ones_like(cdist))
        dir_x = torch.where(cdist > 1e-6, cx_loc / safe_cd, torch.ones_like(cx_loc))
        dir_y = torch.where(cdist > 1e-6, cy_loc / safe_cd, torch.zeros_like(cy_loc))
        push_r = min_center + 0.02
        cx_loc = torch.where(too_close, dir_x * push_r, cx_loc)
        cy_loc = torch.where(too_close, dir_y * push_r, cy_loc)

        # Dynamic vs static velocities & uncertainty growth sigma_v
        is_dyn = active & (torch.rand((batch, m), device=dev, generator=generator) < dynamic_frac)
        v_hi = float(cfg.obs_max_speed_mps) * obs_speed_scale
        v_lo = min(float(cfg.obs_min_dynamic_speed_mps) * obs_speed_scale, v_hi)
        speed = _sample_uniform((batch, m), v_lo, v_hi, device=dev, generator=generator)
        heading_v = _sample_uniform((batch, m), -math.pi, math.pi, device=dev, generator=generator)
        vx_loc = torch.where(is_dyn, speed * torch.cos(heading_v), torch.zeros_like(speed))
        vy_loc = torch.where(is_dyn, speed * torch.sin(heading_v), torch.zeros_like(speed))

        sigma_dyn = _sample_uniform((batch, m), *cfg.obs_sigma_v_dynamic_range, device=dev, generator=generator)
        sigma_v = torch.where(is_dyn, sigma_dyn, torch.full_like(sigma_dyn, float(cfg.obs_sigma_v_static)))

        # Transform centers and velocities into world frame
        cx_w = start_xy[:, 0:1] + c_start * cx_loc - s_start * cy_loc
        cy_w = start_xy[:, 1:2] + s_start * cx_loc + c_start * cy_loc
        vx_w = c_start * vx_loc - s_start * vy_loc
        vy_w = s_start * vx_loc + c_start * vy_loc
        valid_f = active.to(torch.float32)

        tubes = torch.stack([cx_w, cy_w, vx_w, vy_w, r0, sigma_v, valid_f], dim=-1)
        return torch.where(active.unsqueeze(-1), tubes, torch.zeros_like(tubes))

    def resample_local(
        self,
        episode_ids: torch.Tensor,
        s_cursor: torch.Tensor,
        p_stance_xy: torch.Tensor,
        psi_stance: torch.Tensor,
        *,
        num_waypoints: int = DEFAULT_PATH_NUM_WAYPOINTS,
        lookahead_m: float = DEFAULT_PATH_LOOKAHEAD_M,
        include_current: bool = True,
        terminal_eps: float = 1e-5,
    ) -> torch.Tensor:
        """Resample resident paths into ``(*batch, N, 6)`` waypoints in ``F_stance``.

        Matches :func:`supermimic.planner.path_utils.resample_path_local_np` within ``< 1e-5``
        in ``float32``. Invalid or evicted ``episode_ids`` safely return all-zero rows without
        out-of-bounds memory access or GPU->CPU synchronization.
        """
        n = int(num_waypoints)
        if n <= 0:
            raise ValueError(f"num_waypoints must be >= 1, got {num_waypoints}.")
        lh = float(lookahead_m)
        if lh < 0.0:
            raise ValueError(f"lookahead_m must be >= 0, got {lookahead_m}.")

        batch_shape = episode_ids.shape
        if s_cursor.shape != batch_shape:
            raise ValueError(
                f"Expected s_cursor with shape {tuple(batch_shape)}, got {tuple(s_cursor.shape)}."
            )
        if p_stance_xy.shape[:-1] != batch_shape or p_stance_xy.shape[-1] not in (2, 3):
            raise ValueError(
                f"Expected p_stance_xy with shape {tuple(batch_shape) + (2,)} or (..., 3), "
                f"got {tuple(p_stance_xy.shape)}."
            )
        if psi_stance.shape != batch_shape:
            raise ValueError(
                f"Expected psi_stance with shape {tuple(batch_shape)}, got {tuple(psi_stance.shape)}."
            )

        dev = self.device
        flat_b = int(episode_ids.numel())
        if flat_b == 0:
            return torch.zeros((*batch_shape, n, PATH_WAYPOINT_DIM), dtype=torch.float32, device=dev)

        ep_flat = episode_ids.reshape(flat_b).to(device=dev)
        sc_flat = s_cursor.reshape(flat_b).to(device=dev, dtype=torch.float32)
        pst_flat = p_stance_xy[..., :2].reshape(flat_b, 2).to(device=dev, dtype=torch.float32)
        psi_st_flat = psi_stance.reshape(flat_b).to(device=dev, dtype=torch.float32)

        valid = self.table.is_valid(ep_flat)
        slots = self.table.slot_of(ep_flat)
        poly = self.table.polylines[slots]  # (B, K, 5)
        k = self.table.num_knots

        if include_current:
            offsets = (
                torch.zeros((1,), dtype=torch.float32, device=dev)
                if n == 1
                else torch.linspace(0.0, lh, n, dtype=torch.float32, device=dev)
            )
        else:
            offsets = torch.arange(1, n + 1, dtype=torch.float32, device=dev) * (lh / float(n))

        s_q = sc_flat.unsqueeze(1) + offsets.unsqueeze(0)  # (B, N)
        s = poly[..., 4].contiguous()  # (B, K)
        s_start = s[:, 0:1]
        s_end = s[:, -1:]

        if k == 1:
            x_w = poly[:, 0:1, 0].expand(flat_b, n)
            y_w = poly[:, 0:1, 1].expand(flat_b, n)
            psi_w = poly[:, 0:1, 2].expand(flat_b, n)
            v_w = poly[:, 0:1, 3].expand(flat_b, n)
            is_term = torch.ones((flat_b, n), dtype=torch.bool, device=dev)
        else:
            is_term = s_q >= (s_end - float(terminal_eps))
            s_clamped = torch.clamp(s_q, min=s_start, max=s_end)
            idx_hi = torch.searchsorted(s, s_clamped, right=True).clamp(1, k - 1)
            idx_lo = idx_hi - 1

            s_a = torch.gather(s, 1, idx_lo)
            s_b = torch.gather(s, 1, idx_hi)
            ds_seg = s_b - s_a
            safe_ds = torch.where(ds_seg > 1e-12, ds_seg, torch.ones_like(ds_seg))
            alpha = torch.where(ds_seg > 1e-12, (s_clamped - s_a) / safe_ds, torch.zeros_like(ds_seg))
            alpha = alpha.clamp(0.0, 1.0)

            x_k = poly[..., 0]
            y_k = poly[..., 1]
            psi_k = poly[..., 2]
            v_k = poly[..., 3]

            x_a = torch.gather(x_k, 1, idx_lo)
            x_b = torch.gather(x_k, 1, idx_hi)
            y_a = torch.gather(y_k, 1, idx_lo)
            y_b = torch.gather(y_k, 1, idx_hi)
            psi_a = torch.gather(psi_k, 1, idx_lo)
            psi_b = torch.gather(psi_k, 1, idx_hi)
            v_a = torch.gather(v_k, 1, idx_lo)
            v_b = torch.gather(v_k, 1, idx_hi)

            x_w = x_a + alpha * (x_b - x_a)
            y_w = y_a + alpha * (y_b - y_a)
            v_w = v_a + alpha * (v_b - v_a)
            dpsi_seg = _wrap_to_pi_torch(psi_b - psi_a)
            psi_w = psi_a + alpha * dpsi_seg

            x_w = torch.where(is_term, x_k[:, -1:].expand(flat_b, n), x_w)
            y_w = torch.where(is_term, y_k[:, -1:].expand(flat_b, n), y_w)
            psi_w = torch.where(is_term, psi_k[:, -1:].expand(flat_b, n), psi_w)
            v_w = torch.where(is_term, v_k[:, -1:].expand(flat_b, n), v_w)

        dx_w = x_w - pst_flat[:, 0:1]
        dy_w = y_w - pst_flat[:, 1:2]
        c_st = torch.cos(psi_st_flat).unsqueeze(1)
        s_st = torch.sin(psi_st_flat).unsqueeze(1)

        x_loc = c_st * dx_w + s_st * dy_w
        y_loc = -s_st * dx_w + c_st * dy_w
        psi_loc = _wrap_to_pi_torch(psi_w - psi_st_flat.unsqueeze(1))

        out = torch.stack(
            [x_loc, y_loc, torch.cos(psi_loc), torch.sin(psi_loc), v_w, is_term.to(torch.float32)],
            dim=-1,
        )
        out = torch.where(valid.view(flat_b, 1, 1), out, torch.zeros_like(out))
        return out.reshape(*batch_shape, n, PATH_WAYPOINT_DIM)

    def encode_obstacles_local(
        self,
        episode_ids: torch.Tensor,
        t_elapsed: float | torch.Tensor,
        p_stance_xy: torch.Tensor,
        psi_stance: torch.Tensor,
        *,
        num_slots: int = DEFAULT_OBS_NUM_SLOTS,
        max_range_m: float | None = None,
    ) -> torch.Tensor:
        """Encode nearest ``M`` resident obstacle tubes into ``(*batch, M, 7)`` in ``F_stance``.

        Matches :func:`supermimic.planner.path_utils.encode_obstacles_local_np` within ``< 1e-5``
        in ``float32`` (including deterministic lexicographic sorting by ``(surf_dist, center_dist,
        orig_idx)`` via two stable argsorts). Invalid/evicted ``episode_ids`` yield all-zero rows.
        """
        m_out = int(num_slots)
        if m_out < 0:
            raise ValueError(f"num_slots must be >= 0, got {num_slots}.")

        batch_shape = episode_ids.shape
        if p_stance_xy.shape[:-1] != batch_shape or p_stance_xy.shape[-1] not in (2, 3):
            raise ValueError(
                f"Expected p_stance_xy with shape {tuple(batch_shape) + (2,)} or (..., 3), "
                f"got {tuple(p_stance_xy.shape)}."
            )
        if psi_stance.shape != batch_shape:
            raise ValueError(
                f"Expected psi_stance with shape {tuple(batch_shape)}, got {tuple(psi_stance.shape)}."
            )

        dev = self.device
        flat_b = int(episode_ids.numel())
        m_cap = self.table.max_obstacles
        if flat_b == 0 or m_out == 0 or m_cap == 0:
            return torch.zeros((*batch_shape, m_out, OBS_TUBE_SLOT_DIM), dtype=torch.float32, device=dev)

        if isinstance(t_elapsed, torch.Tensor):
            t_t = t_elapsed.to(device=dev, dtype=torch.float32)
            if t_t.ndim == 0:
                dt = t_t.clamp(min=0.0).expand(flat_b).unsqueeze(1)
            elif t_t.shape == batch_shape:
                dt = t_t.reshape(flat_b).clamp(min=0.0).unsqueeze(1)
            else:
                raise ValueError(
                    f"Expected t_elapsed scalar or shape {tuple(batch_shape)}, got {tuple(t_t.shape)}."
                )
        else:
            dt = torch.full((flat_b, 1), max(0.0, float(t_elapsed)), dtype=torch.float32, device=dev)

        ep_flat = episode_ids.reshape(flat_b).to(device=dev)
        pst_flat = p_stance_xy[..., :2].reshape(flat_b, 2).to(device=dev, dtype=torch.float32)
        psi_st_flat = psi_stance.reshape(flat_b).to(device=dev, dtype=torch.float32)

        valid_ep = self.table.is_valid(ep_flat)
        slots = self.table.slot_of(ep_flat)
        tubes = self.table.obs_tubes[slots]  # (B, M_cap, 7)

        vx_w = tubes[..., 2]
        vy_w = tubes[..., 3]
        cx_w = tubes[..., 0] + vx_w * dt
        cy_w = tubes[..., 1] + vy_w * dt
        r0 = tubes[..., 4].clamp(min=0.0)
        sigma_v = tubes[..., 5].clamp(min=0.0)
        r_eff = r0 + sigma_v * dt
        slot_valid = (tubes[..., 6] > 0.5) & valid_ep.unsqueeze(1)

        dc_x = cx_w - pst_flat[:, 0:1]
        dc_y = cy_w - pst_flat[:, 1:2]
        c_st = torch.cos(psi_st_flat).unsqueeze(1)
        s_st = torch.sin(psi_st_flat).unsqueeze(1)

        cx_loc = c_st * dc_x + s_st * dc_y
        cy_loc = -s_st * dc_x + c_st * dc_y
        vx_loc = c_st * vx_w + s_st * vy_w
        vy_loc = -s_st * vx_w + c_st * vy_w

        center_dist = torch.hypot(cx_loc, cy_loc)
        surf_dist = center_dist - r_eff

        if max_range_m is not None:
            slot_valid = slot_valid & (surf_dist <= float(max_range_m))

        inf = torch.full_like(surf_dist, float("inf"))
        cd_key = torch.where(slot_valid, center_dist, inf)
        sd_key = torch.where(slot_valid, surf_dist, inf)

        # Exact lexicographic sort: primary=surf_dist, secondary=center_dist, tertiary=orig_idx
        ord1 = torch.argsort(cd_key, dim=-1, stable=True)
        sd_after_1 = torch.gather(sd_key, -1, ord1)
        ord2 = torch.argsort(sd_after_1, dim=-1, stable=True)
        order = torch.gather(ord1, -1, ord2)

        feats = torch.stack(
            [cx_loc, cy_loc, vx_loc, vy_loc, r_eff, sigma_v, slot_valid.to(torch.float32)],
            dim=-1,
        )
        valid_sorted = torch.gather(slot_valid, -1, order)
        feats_sorted = torch.gather(feats, 1, order.unsqueeze(-1).expand(flat_b, m_cap, OBS_TUBE_SLOT_DIM))
        feats_sorted = torch.where(valid_sorted.unsqueeze(-1), feats_sorted, torch.zeros_like(feats_sorted))

        if m_out <= m_cap:
            out = feats_sorted[:, :m_out, :]
        else:
            out = torch.zeros((flat_b, m_out, OBS_TUBE_SLOT_DIM), dtype=torch.float32, device=dev)
            out[:, :m_cap, :] = feats_sorted

        return out.reshape(*batch_shape, m_out, OBS_TUBE_SLOT_DIM)

    @torch.no_grad()
    def advance_cursor(
        self,
        episode_ids: torch.Tensor,
        s_cursor: torch.Tensor,
        p_xy: torch.Tensor,
        *,
        max_step_ahead_m: float | None = 1.0,
        yaw_curr: torch.Tensor | None = None,
        update_table_env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Monotonically advance path progress cursor ``s_cursor`` within ``[s_cursor, s_cursor + max_step_ahead_m]``.

        Supports both spatial paths (Euclidean segment projection) and ``PATH_INPLACE_TURN``
        episodes (angular projection when ``yaw_curr`` is provided; pins at ``s_cursor`` when
        ``yaw_curr`` is ``None``). Invalid or evicted ``episode_ids`` return ``s_cursor`` unchanged.
        """
        if max_step_ahead_m is not None and float(max_step_ahead_m) < 0.0:
            raise ValueError(f"max_step_ahead_m must be >= 0 or None, got {max_step_ahead_m}.")

        batch_shape = episode_ids.shape
        if s_cursor.shape != batch_shape:
            raise ValueError(
                f"Expected s_cursor with shape {tuple(batch_shape)}, got {tuple(s_cursor.shape)}."
            )
        if p_xy.shape[:-1] != batch_shape or p_xy.shape[-1] not in (2, 3):
            raise ValueError(
                f"Expected p_xy with shape {tuple(batch_shape) + (2,)} or (..., 3), got {tuple(p_xy.shape)}."
            )
        if yaw_curr is not None and yaw_curr.shape != batch_shape:
            raise ValueError(
                f"Expected yaw_curr with shape {tuple(batch_shape)}, got {tuple(yaw_curr.shape)}."
            )

        dev = self.device
        flat_b = int(episode_ids.numel())
        if flat_b == 0:
            return s_cursor.to(device=dev, dtype=torch.float32).clone()

        ep_flat = episode_ids.reshape(flat_b).to(device=dev)
        sc_flat = s_cursor.reshape(flat_b).to(device=dev, dtype=torch.float32)
        q_flat = p_xy[..., :2].reshape(flat_b, 2).to(device=dev, dtype=torch.float32)

        valid = self.table.is_valid(ep_flat)
        slots = self.table.slot_of(ep_flat)
        poly = self.table.polylines[slots]  # (B, K, 5)
        k = self.table.num_knots

        s = poly[..., 4]
        s_start = s[:, 0]
        s_end = s[:, -1]
        s_lo = torch.clamp(sc_flat, min=s_start, max=s_end)
        if max_step_ahead_m is None:
            s_hi = s_end
        else:
            s_hi = torch.minimum(s_lo + float(max_step_ahead_m), s_end)

        if k == 1:
            s_new = torch.where(valid, s_lo, sc_flat)
        else:
            xy = poly[..., 0:2]
            a = xy[:, :-1, :]
            b = xy[:, 1:, :]
            ab = b - a
            ab_sq = (ab * ab).sum(dim=-1)

            s_a = s[:, :-1]
            s_b = s[:, 1:]
            ds = s_b - s_a
            overlap = (s_b >= s_lo.unsqueeze(1)) & (s_a <= s_hi.unsqueeze(1))

            safe_ds = torch.where(ds > 1e-12, ds, torch.ones_like(ds))
            t_lo = torch.where(
                ds > 1e-12, ((s_lo.unsqueeze(1) - s_a) / safe_ds).clamp(0.0, 1.0), torch.zeros_like(ds)
            )
            t_hi = torch.where(
                ds > 1e-12, ((s_hi.unsqueeze(1) - s_a) / safe_ds).clamp(0.0, 1.0), torch.zeros_like(ds)
            )

            qa = q_flat.unsqueeze(1) - a
            dot = (qa * ab).sum(dim=-1)
            safe_ab_sq = torch.where(ab_sq > 1e-12, ab_sq, torch.ones_like(ab_sq))
            t_raw = torch.where(ab_sq > 1e-12, dot / safe_ab_sq, t_lo)
            t = torch.clamp(t_raw, min=t_lo, max=t_hi)

            proj = a + t.unsqueeze(-1) * ab
            diff = q_flat.unsqueeze(1) - proj
            dist_sq = (diff * diff).sum(dim=-1)
            inf = torch.full_like(dist_sq, float("inf"))
            dist_sq = torch.where(overlap, dist_sq, inf)

            best = torch.argmin(dist_sq, dim=-1)
            s_cand = s_a + t * ds
            s_spatial = torch.gather(s_cand, 1, best.unsqueeze(1)).squeeze(1)
            s_spatial = torch.clamp(s_spatial, min=s_lo, max=s_hi)

            if yaw_curr is not None:
                yaw_flat = yaw_curr.reshape(flat_b).to(device=dev, dtype=torch.float32)
                psi = poly[..., 2]
                psi_a = psi[:, :-1]
                psi_b = psi[:, 1:]
                dpsi_seg = _wrap_to_pi_torch(psi_b - psi_a)
                dpsi_q = _wrap_to_pi_torch(yaw_flat.unsqueeze(1) - psi_a)
                has_dp = dpsi_seg.abs() > 1e-12
                safe_dp = torch.where(has_dp, dpsi_seg, torch.ones_like(dpsi_seg))
                t_raw_y = torch.where(has_dp, dpsi_q / safe_dp, t_lo)
                t_y = torch.clamp(t_raw_y, min=t_lo, max=t_hi)
                psi_proj = psi_a + t_y * dpsi_seg
                ang_err = _wrap_to_pi_torch(yaw_flat.unsqueeze(1) - psi_proj).abs()
                ang_err = torch.where(overlap, ang_err, inf)
                best_y = torch.argmin(ang_err, dim=-1)
                s_cand_y = s_a + t_y * ds
                s_yaw = torch.gather(s_cand_y, 1, best_y.unsqueeze(1)).squeeze(1)
                s_yaw = torch.clamp(s_yaw, min=s_lo, max=s_hi)

                is_inplace = self.table.path_family[slots] == PATH_INPLACE_TURN
                s_cand_final = torch.where(is_inplace, s_yaw, s_spatial)
            else:
                s_cand_final = s_spatial

            # Preserve degenerate zero-length path cursors and invalid rows cleanly
            has_len = s_end > s_start
            s_valid = torch.where(has_len, torch.maximum(s_cand_final, s_lo), s_lo)
            s_new = torch.where(valid, s_valid, sc_flat)

        out = s_new.reshape(batch_shape)
        if update_table_env_ids is not None:
            if self.table.env_s_cursor is None:
                raise RuntimeError(
                    "Cannot pass update_table_env_ids when EpisodePathTable has num_envs=0."
                )
            if update_table_env_ids.ndim != 1 or int(update_table_env_ids.shape[0]) != flat_b:
                raise ValueError(
                    f"Expected update_table_env_ids with shape ({flat_b},), "
                    f"got {tuple(update_table_env_ids.shape)}."
                )
            idx = update_table_env_ids.to(device=dev, dtype=torch.long)
            self.table.env_s_cursor[idx] = s_new
        return out


__all__ = [
    "DEFAULT_OBS_NUM_SLOTS",
    "DEFAULT_PATH_FAMILY_WEIGHTS",
    "DEFAULT_PATH_LOOKAHEAD_M",
    "DEFAULT_PATH_NUM_KNOTS",
    "DEFAULT_PATH_NUM_WAYPOINTS",
    "DEFAULT_PATH_TABLE_CAPACITY",
    "DEFAULT_YAW_PROGRESS_SCALE",
    "INVALID_EPISODE_ID",
    "NUM_PATH_FAMILIES",
    "OBS_TUBE_SLOT_DIM",
    "PATH_ARC",
    "PATH_BACKWARD",
    "PATH_EXTRA_STATE_BYTES_PER_ROW",
    "PATH_FAMILY_NAMES",
    "PATH_INPLACE_TURN",
    "PATH_KNOT_DIM",
    "PATH_MID_STOP",
    "PATH_STRAFE",
    "PATH_STRAIGHT",
    "PATH_S_CURVE",
    "PATH_TERMINAL_STOP",
    "PATH_WAYPOINT_DIM",
    "EpisodePathTable",
    "PathFamily",
    "PathGeneratorCfg",
    "RandomPathGenerator",
]
