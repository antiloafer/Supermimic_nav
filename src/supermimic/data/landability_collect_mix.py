"""Pure-PyTorch collection mix config, bucket assignment, uniform feasible sampling, and provenance tags.

Zero ``mjlab``, zero ``mujoco``, and zero ``supermimic.envs`` imports so this module can be shared
across ``StepOutcomeBuffer``, ``LandabilityTrainer``, ``scripts/train/train_landability.py``, and
standalone CPU/CUDA unit tests.

Bucket IDs (``uint8``):
  * ``0`` (``BUCKET_NATURAL``):  A — natural bout / IID policy rollouts
  * ``1`` (``BUCKET_MOMENTUM``): B — momentum-break hazard overrides
  * ``2`` (``BUCKET_UNIFORM``):  C — uniform kinematically + swing-speed feasible overrides
  * ``3`` (``BUCKET_BOUNDARY``): D — boundary-explore extreme feasible overrides
  * ``255`` (``BUCKET_UNKNOWN``): legacy v1 / unspecified

Command source codes (``uint8``):
  * ``0`` (``SRC_NATURAL_BOUT``):   correlated gait bout (``bout_type != 7``)
  * ``1`` (``SRC_NATURAL_IID``):    natural IID step (``bout_type == 7 == BOUT_MIXED_RANDOM``)
  * ``2`` (``SRC_MOMENTUM_BREAK``): Bucket B momentum-break injection
  * ``3`` (``SRC_UNIFORM``):        Bucket C uniform-feasible injection
  * ``4`` (``SRC_BOUNDARY``):       Bucket D boundary-explore injection
  * ``255`` (``SRC_UNKNOWN``):      legacy v1 / unspecified
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch

from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_V_SWING_MAX,
)

# ---------------------------------------------------------------------------
# Canonical Bucket & Source Codes (uint8, single source of truth)
# ---------------------------------------------------------------------------

BUCKET_NATURAL: int = 0
BUCKET_MOMENTUM: int = 1
BUCKET_UNIFORM: int = 2
BUCKET_BOUNDARY: int = 3
BUCKET_UNKNOWN: int = 255

SRC_NATURAL_BOUT: int = 0
SRC_NATURAL_IID: int = 1
SRC_MOMENTUM_BREAK: int = 2
SRC_UNIFORM: int = 3
SRC_BOUNDARY: int = 4
SRC_UNKNOWN: int = 255

# Pure-torch mirror of supermimic.envs.footstep_sampler.BOUT_MIXED_RANDOM (verified in tests).
BOUT_MIXED_RANDOM_ID: int = 7

BUCKET_NAMES: dict[int, str] = {
    BUCKET_NATURAL: "natural",
    BUCKET_MOMENTUM: "momentum",
    BUCKET_UNIFORM: "uniform",
    BUCKET_BOUNDARY: "boundary",
    BUCKET_UNKNOWN: "unknown",
}
BUCKET_NAME_TO_ID: dict[str, int] = {name: bid for bid, name in BUCKET_NAMES.items()}

SRC_NAMES: dict[int, str] = {
    SRC_NATURAL_BOUT: "natural_bout",
    SRC_NATURAL_IID: "natural_iid",
    SRC_MOMENTUM_BREAK: "momentum_break",
    SRC_UNIFORM: "uniform",
    SRC_BOUNDARY: "boundary",
    SRC_UNKNOWN: "unknown",
}
SRC_NAME_TO_ID: dict[str, int] = {name: sid for sid, name in SRC_NAMES.items()}

_RATIO_KEYS: tuple[str, ...] = ("natural", "momentum", "uniform", "boundary")
_V_SWING_SAFETY_EPS: float = 1.0e-4


# ---------------------------------------------------------------------------
# Mix Config, Presets & Parser
# ---------------------------------------------------------------------------


def _check_finite_range(name: str, val: float, lo: float, hi: float | None = None) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if f < lo or (hi is not None and f > hi):
        bound = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{name} must be in {bound}, got {val!r}")
    return f


@dataclass(frozen=True)
class CollectMixCfg:
    """Configuration for A–D bucket ratios and B/C injection parameters."""

    natural: float = 1.0
    momentum: float = 0.0
    uniform: float = 0.0
    boundary: float = 0.0

    # Bucket B (momentum-break) parameters
    break_prob_fast: float = 0.40
    break_prob_slow: float = 0.10
    break_speed_thresh: float = 0.25
    break_abrupt_u1_prob: float = 0.50
    break_stop_prob: float = 0.15

    # Bucket C (uniform-feasible) parameters
    uniform_abrupt_u1_prob: float = 0.25
    uniform_stop_prob: float = 0.12
    uniform_rejection_k: int = 16

    def __post_init__(self) -> None:
        nat = _check_finite_range("natural", self.natural, 0.0, 1.0)
        mom = _check_finite_range("momentum", self.momentum, 0.0, 1.0)
        uni = _check_finite_range("uniform", self.uniform, 0.0, 1.0)
        bnd = _check_finite_range("boundary", self.boundary, 0.0, 1.0)
        total = nat + mom + uni + bnd
        if abs(total - 1.0) > 1.0e-6:
            raise ValueError(
                f"CollectMixCfg ratios (natural={nat}, momentum={mom}, uniform={uni}, "
                f"boundary={bnd}) must sum to 1.0 (tol=1e-6), got {total:.9f}."
            )
        _check_finite_range("break_prob_fast", self.break_prob_fast, 0.0, 1.0)
        _check_finite_range("break_prob_slow", self.break_prob_slow, 0.0, 1.0)
        _check_finite_range("break_speed_thresh", self.break_speed_thresh, 0.0)
        _check_finite_range("break_abrupt_u1_prob", self.break_abrupt_u1_prob, 0.0, 1.0)
        _check_finite_range("break_stop_prob", self.break_stop_prob, 0.0, 1.0)
        _check_finite_range("uniform_abrupt_u1_prob", self.uniform_abrupt_u1_prob, 0.0, 1.0)
        _check_finite_range("uniform_stop_prob", self.uniform_stop_prob, 0.0, 1.0)
        if isinstance(self.uniform_rejection_k, bool) or not isinstance(self.uniform_rejection_k, int):
            raise TypeError(
                f"uniform_rejection_k must be an int >= 1, got {self.uniform_rejection_k!r}"
            )
        if self.uniform_rejection_k < 1:
            raise ValueError(f"uniform_rejection_k must be >= 1, got {self.uniform_rejection_k}")

    @property
    def is_legacy_compatible(self) -> bool:
        """True iff only natural (A) and boundary (D) buckets have non-zero share."""
        return self.momentum == 0.0 and self.uniform == 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CollectMixCfg:
        return cls(
            natural=float(d.get("natural", cls.natural)),
            momentum=float(d.get("momentum", cls.momentum)),
            uniform=float(d.get("uniform", cls.uniform)),
            boundary=float(d.get("boundary", cls.boundary)),
            break_prob_fast=float(d.get("break_prob_fast", cls.break_prob_fast)),
            break_prob_slow=float(d.get("break_prob_slow", cls.break_prob_slow)),
            break_speed_thresh=float(d.get("break_speed_thresh", cls.break_speed_thresh)),
            break_abrupt_u1_prob=float(d.get("break_abrupt_u1_prob", cls.break_abrupt_u1_prob)),
            break_stop_prob=float(d.get("break_stop_prob", cls.break_stop_prob)),
            uniform_abrupt_u1_prob=float(d.get("uniform_abrupt_u1_prob", cls.uniform_abrupt_u1_prob)),
            uniform_stop_prob=float(d.get("uniform_stop_prob", cls.uniform_stop_prob)),
            uniform_rejection_k=int(d.get("uniform_rejection_k", cls.uniform_rejection_k)),
        )


COLLECT_MIX_PRESETS: dict[str, CollectMixCfg] = {
    "legacy": CollectMixCfg(natural=1.0, momentum=0.0, uniform=0.0, boundary=0.0),
    "v2": CollectMixCfg(natural=0.40, momentum=0.25, uniform=0.20, boundary=0.15),
}


def parse_collect_mix(spec: str | None, *, legacy_boundary_ratio: float = 0.0) -> CollectMixCfg:
    """Parse a collection mix specification into a validated :class:`CollectMixCfg`.

    Accepted forms:
      * ``None``, ``""``, or ``"legacy"``: 2-bucket legacy mix using ``legacy_boundary_ratio``
        for ``boundary`` and ``1 - legacy_boundary_ratio`` for ``natural``.
      * Preset name in :data:`COLLECT_MIX_PRESETS` (e.g. ``"v2"``).
      * Comma-separated ``key=value`` pairs (e.g. ``"natural=0.4,momentum=0.25,uniform=0.2,boundary=0.15"``);
        omitted ratio keys default to ``0.0`` and optional B/C parameters may also be overridden.
      * Four comma-separated floats in canonical order ``"natural,momentum,uniform,boundary"``.
    """
    if spec is None or str(spec).strip() == "" or str(spec).strip().lower() == "legacy":
        r = _check_finite_range("legacy_boundary_ratio", legacy_boundary_ratio, 0.0, 1.0)
        return CollectMixCfg(natural=1.0 - r, momentum=0.0, uniform=0.0, boundary=r)

    raw = str(spec).strip()
    key_l = raw.lower()
    if key_l in COLLECT_MIX_PRESETS:
        return COLLECT_MIX_PRESETS[key_l]

    parts = [p.strip() for p in raw.split(",")]
    if any(p == "" for p in parts):
        raise ValueError(f"Invalid empty entry in collect mix spec {spec!r}.")

    if any("=" in p for p in parts):
        allowed_float_fields = {
            "natural",
            "momentum",
            "uniform",
            "boundary",
            "break_prob_fast",
            "break_prob_slow",
            "break_speed_thresh",
            "break_abrupt_u1_prob",
            "break_stop_prob",
            "uniform_abrupt_u1_prob",
            "uniform_stop_prob",
        }
        allowed_int_fields = {"uniform_rejection_k"}
        parsed: dict[str, Any] = {k: 0.0 for k in _RATIO_KEYS}
        seen: set[str] = set()
        for part in parts:
            if "=" not in part:
                raise ValueError(
                    f"Cannot mix positional and key=value entries in collect mix spec {spec!r}."
                )
            k_raw, v_raw = part.split("=", 1)
            k = k_raw.strip().lower()
            v_str = v_raw.strip()
            if k in seen:
                raise ValueError(f"Duplicate key {k!r} in collect mix spec {spec!r}.")
            seen.add(k)
            if k in allowed_float_fields:
                try:
                    parsed[k] = float(v_str)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid float value for {k!r} in collect mix spec {spec!r}: {v_str!r}"
                    ) from exc
            elif k in allowed_int_fields:
                try:
                    parsed[k] = int(v_str)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid int value for {k!r} in collect mix spec {spec!r}: {v_str!r}"
                    ) from exc
            else:
                raise ValueError(
                    f"Unknown key {k!r} in collect mix spec {spec!r}; "
                    f"expected preset {tuple(COLLECT_MIX_PRESETS)} or keys from "
                    f"{sorted(allowed_float_fields | allowed_int_fields)}."
                )
        return CollectMixCfg(**parsed)

    if len(parts) == 4:
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(
                f"Invalid collect mix spec {spec!r}; expected preset {tuple(COLLECT_MIX_PRESETS)}, "
                "key=value CSV, or 4 floats 'natural,momentum,uniform,boundary'."
            ) from exc
        return CollectMixCfg(natural=vals[0], momentum=vals[1], uniform=vals[2], boundary=vals[3])

    raise ValueError(
        f"Invalid collect mix spec {spec!r}; expected preset {tuple(COLLECT_MIX_PRESETS)}, "
        "key=value CSV, or 4 floats 'natural,momentum,uniform,boundary'."
    )


# ---------------------------------------------------------------------------
# Deterministic Env Bucket Assignment
# ---------------------------------------------------------------------------


def assign_env_buckets(
    num_envs: int,
    cfg: CollectMixCfg,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Assign each env deterministically to a contiguous bucket slice in ``[boundary | uniform | momentum | natural]``.

    * For 2-bucket legacy configs (``cfg.momentum == 0 and cfg.uniform == 0``), uses exact Python
      ``min(n, max(0, round(n * cfg.boundary)))`` for the ``boundary`` prefix so it matches legacy
      ``train_landability.py`` bit-for-bit even on ``.5`` half-integers.
    * For general mixes, uses largest-remainder rounding with deterministic tie-breaking preferring
      larger target ratio, then ``natural > momentum > uniform > boundary``; zero-ratio buckets
      always receive ``0`` envs.

    Returns:
        ``(num_envs,)`` ``torch.uint8`` tensor on ``device``.
    """
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 0:
        raise ValueError(f"num_envs must be a non-negative int, got {num_envs!r}")
    dev = torch.device(device)
    n = int(num_envs)
    if n == 0:
        return torch.empty(0, dtype=torch.uint8, device=dev)

    order_ids = (BUCKET_BOUNDARY, BUCKET_UNIFORM, BUCKET_MOMENTUM, BUCKET_NATURAL)
    ratios = (cfg.boundary, cfg.uniform, cfg.momentum, cfg.natural)

    if cfg.is_legacy_compatible:
        n_b = min(n, max(0, round(n * cfg.boundary)))
        counts = [n_b, 0, 0, n - n_b]
    else:
        total = sum(ratios)
        raw = [n * (r / total) for r in ratios]
        counts = [math.floor(x) for x in raw]
        rem = [x - c for x, c in zip(raw, counts, strict=True)]
        leftover = n - sum(counts)
        if leftover > 0:
            active_idx = [i for i, r in enumerate(ratios) if r > 0.0]
            # Deterministic tie-break: largest remainder, then largest target ratio, then natural->boundary (-i).
            ranked = sorted(active_idx, key=lambda i: (-rem[i], -ratios[i], -i))
            for j in range(leftover):
                counts[ranked[j]] += 1
        elif leftover < 0:
            # Defensive guard against extreme floating-point edge cases.
            active_idx = [i for i, c in enumerate(counts) if c > 0]
            ranked = sorted(active_idx, key=lambda i: (rem[i], ratios[i], i))
            for j in range(-leftover):
                counts[ranked[j]] -= 1

    out = torch.empty(n, dtype=torch.uint8, device=dev)
    offset = 0
    for bid, cnt in zip(order_ids, counts, strict=True):
        if cnt > 0:
            out[offset : offset + cnt].fill_(bid)
            offset += cnt
    return out


# ---------------------------------------------------------------------------
# Pure-PyTorch G1 Kinematic Mask & Uniform Feasible Step Sampler
# ---------------------------------------------------------------------------


def rel_step_kinematic_mask_torch(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: torch.Tensor,
    *,
    tol: float = 1.0e-6,
) -> torch.Tensor:
    """Branchless pure-PyTorch mirror of ``planner.landability_np.check_step_kinematics_batch_np``.

    Enforces (with zero GPU->CPU sync):
      1. Stance-frame box (``tol=1e-6``): ``dx in [-0.22, +0.38]``, ``sign_y * dy in [0.15, 0.36]``.
      2. Asymmetric yaw (``tol=1e-6``): ``sign_y * wrap_to_pi(dpsi) in [-0.22, +0.45]``.
      3. Reverse landing-frame ``F_land`` anti-crossover (``tol=1e-6``): ``>= 0.15 m``.
      4. Coupled reachability ellipsoid (exact ``<= G1_ELLIPSOID_LIMIT = 1.35``, matching
         ``check_step_kinematics_batch_np``):
         ``(dx / dx_lim)^2 + ((|dy| - 0.24) / 0.16)^2 + (dpsi / 0.52)^2 <= 1.35``.
    """
    dx_b, dy_b, dpsi_b, sign_b = torch.broadcast_tensors(dx, dy, dpsi, sign_y)
    dtype = torch.promote_types(dx_b.dtype, dy_b.dtype)
    dtype = torch.promote_types(dtype, dpsi_b.dtype)
    dtype = torch.promote_types(dtype, sign_b.dtype)
    if not dtype.is_floating_point:
        dtype = torch.float32

    dx_f = dx_b.to(dtype=dtype)
    dy_f = dy_b.to(dtype=dtype)
    dpsi_f = dpsi_b.to(dtype=dtype)
    sign_f = sign_b.to(dtype=dtype)
    eps = float(tol)

    dpsi_w = torch.atan2(torch.sin(dpsi_f), torch.cos(dpsi_f))
    ok_dx = (dx_f >= (-G1_MAX_DX_BWD - eps)) & (dx_f <= (G1_MAX_DX_FWD + eps))
    signed_dpsi = sign_f * dpsi_w
    ok_dpsi = (signed_dpsi >= (-G1_MAX_DPSI_INWARD - eps)) & (
        signed_dpsi <= (G1_MAX_DPSI_OUTWARD + eps)
    )
    dy_out = sign_f * dy_f
    ok_dy_fwd = (dy_out >= (G1_MIN_LATERAL_Y - eps)) & (dy_out <= (G1_MAX_LATERAL_Y + eps))

    # Reverse F_land relative y of stance foot: dy_stance_in_land = sin(dpsi)*dx - cos(dpsi)*dy
    c_l = torch.cos(dpsi_w)
    s_l = torch.sin(dpsi_w)
    dy_stance_in_land = s_l * dx_f - c_l * dy_f
    ok_dy_rev = torch.where(
        sign_f > 0.0,
        dy_stance_in_land <= (-G1_MIN_LATERAL_Y + eps),
        dy_stance_in_land >= (G1_MIN_LATERAL_Y - eps),
    )

    dx_lim = torch.where(
        dx_f >= 0.0,
        torch.full_like(dx_f, G1_MAX_DX_FWD),
        torch.full_like(dx_f, G1_MAX_DX_BWD),
    )
    ell = (
        (dx_f / dx_lim) ** 2
        + ((dy_f.abs() - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2
        + (dpsi_w / 0.52) ** 2
    )
    ok_ell = ell <= G1_ELLIPSOID_LIMIT
    return ok_dx & ok_dpsi & ok_dy_fwd & ok_dy_rev & ok_ell


def sample_uniform_feasible_rel_step(
    sign_y: torch.Tensor,
    swing_start_xy: torch.Tensor,
    *,
    k: int = 16,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed-shape zero-sync uniform feasible relative footstep sampler via ``k``-candidate rejection.

    Draws ``k`` uniform candidates per element across the G1 kinematic box, masks by BOTH
    :func:`rel_step_kinematic_mask_torch` and swing-speed reachability
    ``||p_land - swing_start_xy|| <= (G1_V_SWING_MAX - 1e-4) * G1_STEP_T_MAX``, selects the first
    feasible candidate deterministically (safe under ``torch.use_deterministic_algorithms(True)``),
    and falls back to neutral stance ``(0.0, sign_y * G1_NOMINAL_STANCE_WIDTH, 0.0)`` when all ``k``
    candidates fail (e.g. extreme ``swing_start_xy``).

    Samples ``t_dur ~ U[t_lo, G1_STEP_T_MAX]`` where
    ``t_lo = clamp(||p_land - swing_start_xy|| / (G1_V_SWING_MAX - 1e-4), G1_STEP_T_MIN, G1_STEP_T_MAX)``.

    Args:
        sign_y: ``(*lead,)`` tensor of ``+1.0`` (left swing) or ``-1.0`` (right swing).
        swing_start_xy: ``(*lead, 2)`` swinging foot start XY in the target stance frame.
        k: Number of rejection candidates drawn per element (``>= 1``).
        generator: Optional ``torch.Generator`` on ``sign_y.device``.

    Returns:
        ``(dx, dy, dpsi, t_dur)`` each of shape ``(*lead,)`` on ``sign_y.device``.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an int >= 1, got {k!r}")

    dev = sign_y.device
    dtype = sign_y.dtype if sign_y.is_floating_point() else torch.float32
    sign_f = sign_y.to(device=dev, dtype=dtype)
    lead = sign_f.shape
    sw_xy = swing_start_xy.to(device=dev, dtype=dtype)
    if sw_xy.shape != (*lead, 2):
        raise ValueError(
            f"swing_start_xy must have shape {(*lead, 2)}, got {tuple(sw_xy.shape)}"
        )

    cand_shape = (*lead, k)
    u_dx = torch.rand(cand_shape, device=dev, dtype=dtype, generator=generator)
    u_lat = torch.rand(cand_shape, device=dev, dtype=dtype, generator=generator)
    u_yaw = torch.rand(cand_shape, device=dev, dtype=dtype, generator=generator)

    dx_c = -G1_MAX_DX_BWD + (G1_MAX_DX_FWD + G1_MAX_DX_BWD) * u_dx
    lat_c = G1_MIN_LATERAL_Y + (G1_MAX_LATERAL_Y - G1_MIN_LATERAL_Y) * u_lat
    dy_c = sign_f.unsqueeze(-1) * lat_c
    yaw_s_c = -G1_MAX_DPSI_INWARD + (G1_MAX_DPSI_OUTWARD + G1_MAX_DPSI_INWARD) * u_yaw
    dpsi_c = sign_f.unsqueeze(-1) * yaw_s_c

    v_lim = G1_V_SWING_MAX - _V_SWING_SAFETY_EPS
    max_chord = v_lim * G1_STEP_T_MAX
    kin_ok = rel_step_kinematic_mask_torch(dx_c, dy_c, dpsi_c, sign_f.unsqueeze(-1))
    chord_c = torch.hypot(dx_c - sw_xy[..., 0:1], dy_c - sw_xy[..., 1:2])
    speed_ok = chord_c <= max_chord
    valid = kin_ok & speed_ok

    # Assign strictly decreasing positive priorities [k, k-1, ..., 1] so argmax uniquely picks the
    # earliest True entry (deterministic on CPU & CUDA even under use_deterministic_algorithms).
    any_valid = valid.any(dim=-1)
    priority = torch.arange(k, 0, -1, device=dev, dtype=torch.int32)
    first_idx = (valid.to(dtype=torch.int32) * priority).argmax(dim=-1, keepdim=True)

    dx_pick = dx_c.gather(-1, first_idx).squeeze(-1)
    dy_pick = dy_c.gather(-1, first_idx).squeeze(-1)
    dpsi_pick = dpsi_c.gather(-1, first_idx).squeeze(-1)

    zeros = torch.zeros_like(sign_f)
    dx = torch.where(any_valid, dx_pick, zeros)
    dy = torch.where(any_valid, dy_pick, sign_f * G1_NOMINAL_STANCE_WIDTH)
    dpsi = torch.where(any_valid, dpsi_pick, zeros)

    chord = torch.hypot(dx - sw_xy[..., 0], dy - sw_xy[..., 1])
    t_lo = (chord / v_lim).clamp(min=G1_STEP_T_MIN, max=G1_STEP_T_MAX)
    u_t = torch.rand(lead, device=dev, dtype=dtype, generator=generator)
    t_dur = (t_lo + (G1_STEP_T_MAX - t_lo) * u_t).clamp(min=G1_STEP_T_MIN, max=G1_STEP_T_MAX)
    return dx, dy, dpsi, t_dur


# ---------------------------------------------------------------------------
# Command Source Tracking Helpers (zero sync, branchless)
# ---------------------------------------------------------------------------


def natural_source_code(bout_type: torch.Tensor) -> torch.Tensor:
    """Map ``bout_type`` tensor to ``uint8`` ``SRC_NATURAL_BOUT`` (0) or ``SRC_NATURAL_IID`` (1)."""
    dev = bout_type.device
    is_iid = bout_type == BOUT_MIXED_RANDOM_ID
    bout_val = torch.full(bout_type.shape, SRC_NATURAL_BOUT, dtype=torch.uint8, device=dev)
    iid_val = torch.full(bout_type.shape, SRC_NATURAL_IID, dtype=torch.uint8, device=dev)
    return torch.where(is_iid, iid_val, bout_val)


def update_source_slots(
    src_u1: torch.Tensor,
    src_u2: torch.Tensor,
    *,
    did_cont: torch.Tensor,
    did_exit_ds: torch.Tensor,
    natural_u2_code: torch.Tensor,
    rep_u1: torch.Tensor,
    rep_u2: torch.Tensor,
    rep_code: int | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless per-step source-slot state transition for ``(src_u1, src_u2)`` (zero sync).

    Transition semantics per env:
      1. ``did_exit_ds``: fresh swing start out of DS-stop sets both ``u1`` and ``u2`` from
         ``natural_u2_code``.
      2. ``did_cont``: touchdown promotion shifts prior ``src_u2 -> u1`` and sets ``u2`` from
         ``natural_u2_code``. (Callers should include closing-stop promotions without gating on
         ``cur_sf1 <= 0.5`` so promoted closing-stop ``u2`` tags propagate into ``u1``.)
      3. ``rep_u1`` / ``rep_u2``: active bucket overrides overwrite ``u1`` and/or ``u2`` with
         ``rep_code`` (scalar ``int`` or per-env ``uint8`` tensor).
    """
    dev = src_u1.device
    u1 = src_u1.to(device=dev, dtype=torch.uint8)
    u2 = src_u2.to(device=dev, dtype=torch.uint8)
    dc = did_cont.to(device=dev, dtype=torch.bool)
    dx = did_exit_ds.to(device=dev, dtype=torch.bool)
    nat = natural_u2_code.to(device=dev, dtype=torch.uint8)
    r1 = rep_u1.to(device=dev, dtype=torch.bool)
    r2 = rep_u2.to(device=dev, dtype=torch.bool)
    if isinstance(rep_code, torch.Tensor):
        rc = rep_code.to(device=dev, dtype=torch.uint8)
    else:
        rc = torch.full(u1.shape, int(rep_code), dtype=torch.uint8, device=dev)

    base_u1 = torch.where(dx, nat, torch.where(dc, u2, u1))
    base_u2 = torch.where(dx | dc, nat, u2)
    out_u1 = torch.where(r1, rc, base_u1)
    out_u2 = torch.where(r2, rc, base_u2)
    return out_u1, out_u2


__all__ = [
    "BOUT_MIXED_RANDOM_ID",
    "BUCKET_BOUNDARY",
    "BUCKET_MOMENTUM",
    "BUCKET_NAMES",
    "BUCKET_NAME_TO_ID",
    "BUCKET_NATURAL",
    "BUCKET_UNIFORM",
    "BUCKET_UNKNOWN",
    "COLLECT_MIX_PRESETS",
    "SRC_BOUNDARY",
    "SRC_MOMENTUM_BREAK",
    "SRC_NAMES",
    "SRC_NAME_TO_ID",
    "SRC_NATURAL_BOUT",
    "SRC_NATURAL_IID",
    "SRC_UNIFORM",
    "SRC_UNKNOWN",
    "CollectMixCfg",
    "assign_env_buckets",
    "natural_source_code",
    "parse_collect_mix",
    "rel_step_kinematic_mask_torch",
    "sample_uniform_feasible_rel_step",
    "update_source_slots",
]
