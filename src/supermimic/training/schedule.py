"""Cosine learning-rate schedule (paper Table A.5) and Omni-Walk V2 (`free_walk`) smooth curriculum."""

from __future__ import annotations

import math
from dataclasses import dataclass


def cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    final_ratio: float = 0.03,
    decay_fraction: float = 250_000 / 320_000,
    warmup_steps: int = 0,
) -> float:
    decay_steps = max(1, int(total_steps * decay_fraction))
    w = max(0, int(warmup_steps))
    if w > 0:
        eff_w = min(w, decay_steps)
        if step < eff_w:
            frac = max(0.0, float(step)) / float(eff_w)
            return base_lr * (0.05 + 0.95 * frac)
        if step >= decay_steps:
            return base_lr * final_ratio
        cos = 0.5 * (1.0 + math.cos(math.pi * (step - eff_w) / max(1, decay_steps - eff_w)))
        return base_lr * (final_ratio + (1.0 - final_ratio) * cos)
    if step >= decay_steps:
        return base_lr * final_ratio
    cos = 0.5 * (1.0 + math.cos(math.pi * step / decay_steps))
    return base_lr * (final_ratio + (1.0 - final_ratio) * cos)


@dataclass
class FreeWalkCurriculumCfg:
    """Iteration-progress driven continuous cosine curriculum for Omni-Walk V2 (`free_walk`).

    Defaults match Section 5.3 of the Omni-Walk V2 design spec:
      - Phase 1 (0.00 -> 0.25): gait formation (w_amp=1.0, cmd_scale 0.50->0.75, no pushes, mu [0.35, 1.25])
      - Phase 2 (0.25 -> 0.55): AMP annealing + full velocity + light push (w_amp 1.0->0.20, cmd 0.75->1.0,
        agile 0->0.15, push 0->0.35, imag_push 0->0.12, mu [0.25, 1.35])
      - Phase 3 (0.55 -> 1.00): free exploration + strong dual impulse (w_amp=0.20, cmd=1.0, agile=0.15,
        push 0.35->1.0, imag_push 0.12->0.35, mu [0.20, 1.35])
    """

    phase1_end: float = 0.25
    phase2_end: float = 0.55
    w_amp_start: float = 1.0
    w_amp_end: float = 0.20
    cmd_scale_start: float = 0.50
    cmd_scale_mid: float = 0.75
    cmd_scale_end: float = 1.0
    agile_prob_start: float = 0.0
    agile_prob_end: float = 0.15
    push_scale_mid: float = 0.35
    push_scale_end: float = 1.0
    imag_push_prob_mid: float = 0.12
    imag_push_prob_end: float = 0.35
    mu_range_p1: tuple[float, float] = (0.35, 1.25)
    mu_range_p2: tuple[float, float] = (0.25, 1.35)
    mu_range_p3: tuple[float, float] = (0.20, 1.35)


@dataclass(frozen=True)
class FreeWalkSchedule:
    """Instantaneous curriculum parameters evaluated at a given training iteration."""

    progress: float
    phase: int
    w_amp: float
    cmd_scale: float
    agile_prob: float
    push_scale: float
    imag_push_prob: float
    mu_range: tuple[float, float]


def _smooth_cosine(u: float, a: float, b: float) -> float:
    if b <= a:
        return 1.0 if u >= b else 0.0
    t = min(1.0, max(0.0, (u - a) / (b - a)))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def free_walk_curriculum_at(
    iteration: int,
    total_iterations: int,
    cfg: FreeWalkCurriculumCfg | None = None,
) -> FreeWalkSchedule:
    """Evaluate the smooth piecewise-cosine Omni-Walk V2 curriculum at ``iteration``."""
    c = cfg if cfg is not None else FreeWalkCurriculumCfg()
    u = min(1.0, max(0.0, float(iteration) / float(max(1, total_iterations))))
    p1 = float(c.phase1_end)
    p2 = float(c.phase2_end)

    s1 = _smooth_cosine(u, 0.0, p1)
    s2 = _smooth_cosine(u, p1, p2)
    s3 = _smooth_cosine(u, p2, 1.0)

    w_amp = c.w_amp_start + (c.w_amp_end - c.w_amp_start) * s2
    cmd_scale = c.cmd_scale_start + (c.cmd_scale_mid - c.cmd_scale_start) * s1 + (c.cmd_scale_end - c.cmd_scale_mid) * s2
    agile_prob = c.agile_prob_start + (c.agile_prob_end - c.agile_prob_start) * s2
    push_scale = c.push_scale_mid * s2 + (c.push_scale_end - c.push_scale_mid) * s3
    imag_push_prob = c.imag_push_prob_mid * s2 + (c.imag_push_prob_end - c.imag_push_prob_mid) * s3

    if u < p1:
        phase = 1
        mu_range = (float(c.mu_range_p1[0]), float(c.mu_range_p1[1]))
    elif u < p2:
        phase = 2
        mu_range = (float(c.mu_range_p2[0]), float(c.mu_range_p2[1]))
    else:
        phase = 3
        mu_range = (float(c.mu_range_p3[0]), float(c.mu_range_p3[1]))

    return FreeWalkSchedule(
        progress=u,
        phase=phase,
        w_amp=float(w_amp),
        cmd_scale=float(cmd_scale),
        agile_prob=float(agile_prob),
        push_scale=float(push_scale),
        imag_push_prob=float(imag_push_prob),
        mu_range=mu_range,
    )


@dataclass
class FootstepCurriculumCfg:
    """Iteration-progress driven continuous cosine curriculum for discrete ``footstep_walk``."""

    enable_push: bool = False
    phase1_end: float = 0.25
    phase2_end: float = 0.60
    ramp_end: float = 0.72
    w_amp_start: float = 0.20
    w_amp_end: float = 0.15
    step_scale_start: float = 0.45
    step_scale_mid: float = 0.75
    step_scale_end: float = 1.0
    retarget_prob_start: float = 0.0
    retarget_prob_mid: float = 0.18
    retarget_prob_end: float = 0.25
    push_scale_mid: float = 0.35
    push_scale_end: float = 0.85
    imag_push_prob_mid: float = 0.12
    imag_push_prob_end: float = 0.30
    mu_range_p1: tuple[float, float] = (0.35, 1.25)
    mu_range_p2: tuple[float, float] = (0.25, 1.35)
    mu_range_p3: tuple[float, float] = (0.20, 1.35)


@dataclass(frozen=True)
class FootstepSchedule:
    """Instantaneous discrete footstep curriculum parameters at a given training iteration."""

    progress: float
    phase: int
    w_amp: float
    step_scale: float
    retarget_prob: float
    push_scale: float
    imag_push_prob: float
    mu_range: tuple[float, float]


def footstep_walk_curriculum_at(
    iteration: int,
    total_iterations: int,
    cfg: FootstepCurriculumCfg | None = None,
) -> FootstepSchedule:
    """Evaluate the smooth piecewise-cosine discrete ``footstep_walk`` curriculum at ``iteration``."""
    c = cfg if cfg is not None else FootstepCurriculumCfg()
    u = min(1.0, max(0.0, float(iteration) / float(max(1, total_iterations))))
    p1 = float(c.phase1_end)
    p2 = float(c.phase2_end)
    ramp_end = max(p2, min(1.0, float(c.ramp_end)))

    s1 = _smooth_cosine(u, 0.0, p1)
    s2 = _smooth_cosine(u, p1, p2)
    s3 = _smooth_cosine(u, p2, ramp_end)

    w_amp = c.w_amp_start + (c.w_amp_end - c.w_amp_start) * s2
    step_scale = (
        c.step_scale_start
        + (c.step_scale_mid - c.step_scale_start) * s1
        + (c.step_scale_end - c.step_scale_mid) * s2
    )
    retarget_prob = (
        c.retarget_prob_start
        + (c.retarget_prob_mid - c.retarget_prob_start) * s2
        + (c.retarget_prob_end - c.retarget_prob_mid) * s3
    )
    if c.enable_push:
        push_scale = c.push_scale_mid * s2 + (c.push_scale_end - c.push_scale_mid) * s3
        imag_push_prob = c.imag_push_prob_mid * s2 + (c.imag_push_prob_end - c.imag_push_prob_mid) * s3
    else:
        push_scale = 0.0
        imag_push_prob = 0.0

    if u < p1:
        phase = 1
    elif u < p2:
        phase = 2
    else:
        phase = 3

    mu_lo = (
        float(c.mu_range_p1[0])
        + (float(c.mu_range_p2[0]) - float(c.mu_range_p1[0])) * s2
        + (float(c.mu_range_p3[0]) - float(c.mu_range_p2[0])) * s3
    )
    mu_hi = (
        float(c.mu_range_p1[1])
        + (float(c.mu_range_p2[1]) - float(c.mu_range_p1[1])) * s2
        + (float(c.mu_range_p3[1]) - float(c.mu_range_p2[1])) * s3
    )
    mu_range = (float(mu_lo), float(mu_hi))

    return FootstepSchedule(
        progress=u,
        phase=phase,
        w_amp=float(w_amp),
        step_scale=float(step_scale),
        retarget_prob=float(retarget_prob),
        push_scale=float(push_scale),
        imag_push_prob=float(imag_push_prob),
        mu_range=mu_range,
    )


def _validate_gen2_ratios(
    learned: float,
    boundary: float,
    retarget_stop: float,
    min_boundary_floor: float,
) -> tuple[float, float, float, float]:
    """Validate Gen 2+ 70/20/10 mixture ratios and Triple Anti-Collapse Lock #1 floor."""
    l_r = float(learned)
    b_r = float(boundary)
    r_r = float(retarget_stop)
    b_floor = float(min_boundary_floor)
    for name, val in (
        ("learned_path_ratio", l_r),
        ("boundary_explore_ratio", b_r),
        ("retarget_stop_ratio", r_r),
        ("min_boundary_explore_ratio", b_floor),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")
    if not (0.0 < b_floor <= 1.0):
        raise ValueError(
            f"min_boundary_explore_ratio must be in (0, 1] (anti-collapse floor > 0), got {b_floor}"
        )
    for name, val in (
        ("learned_path_ratio", l_r),
        ("boundary_explore_ratio", b_r),
        ("retarget_stop_ratio", r_r),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val}")
    total = l_r + b_r + r_r
    if abs(total - 1.0) > 1.0e-6:
        raise ValueError(
            "Gen2MixedCmdCfg ratios must sum to 1.0 "
            f"(learned={l_r}, boundary={b_r}, retarget_stop={r_r}, sum={total:.8f})"
        )
    if b_r < b_floor - 1.0e-9:
        raise ValueError(
            f"boundary_explore_ratio ({b_r}) must be >= min_boundary_explore_ratio ({b_floor}) "
            "(Triple Anti-Collapse Lock #1)"
        )
    return l_r, b_r, r_r, b_floor


@dataclass
class Gen2MixedCmdCfg:
    """Opt-in Gen 2+ 70/20/10 mixed-command configuration for low-level finetuning (Decision D2, default OFF).

    Per-env bucket mixture:
      - ``learned_path_ratio`` (default ``0.70``): frozen ``FootstepSamplerNet`` conditioned on
        ``EpisodePathTable`` + ``RandomPathGenerator`` (``~12.5 Hz`` / ``0.08 s`` + touchdown replanning).
      - ``boundary_explore_ratio`` (default ``0.20``): v3 8-bout + ``BOUT_MIXED_RANDOM`` with
        ``boundary_extreme_prob`` extreme valid edge steps; NEVER annealed below
        ``min_boundary_explore_ratio`` (Triple Anti-Collapse Lock #1).
      - ``retarget_stop_ratio`` (default ``0.10``): elevated mid-swing retargeting inside
        ``[0.20, 0.65]`` and closing/emergency stop transitions.
    """

    enabled: bool = False
    sampler_ckpt: str | None = None
    learned_path_ratio: float = 0.70
    boundary_explore_ratio: float = 0.20
    retarget_stop_ratio: float = 0.10
    min_boundary_explore_ratio: float = 0.20
    boundary_extreme_prob: float = 0.50
    retarget_bucket_retarget_prob: float = 0.60
    retarget_bucket_stop_prob: float = 0.35
    replan_period_s: float = 0.08
    deterministic_sampler: bool = False
    obstacle_prob: float = 0.50
    path_table_capacity: int = 16384
    path_max_waypoints: int = 32
    path_max_obs: int = 6
    ramp_iters: int = 0
    ramp_fraction: float = 0.0

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        if self.sampler_ckpt is not None:
            text = str(self.sampler_ckpt).strip()
            self.sampler_ckpt = None if (not text or text.lower() == "none") else text
        if self.enabled and self.sampler_ckpt is None:
            raise ValueError(
                "Gen2MixedCmdCfg(enabled=True) requires a non-empty sampler_ckpt path "
                "(--gen2-mixed-cmd.sampler-ckpt)"
            )
        _validate_gen2_ratios(
            self.learned_path_ratio,
            self.boundary_explore_ratio,
            self.retarget_stop_ratio,
            self.min_boundary_explore_ratio,
        )
        for prob_name in (
            "boundary_extreme_prob",
            "retarget_bucket_retarget_prob",
            "retarget_bucket_stop_prob",
            "obstacle_prob",
            "ramp_fraction",
        ):
            val = float(getattr(self, prob_name))
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"{prob_name} must be finite and in [0, 1], got {val}")
            setattr(self, prob_name, val)
        self.replan_period_s = float(self.replan_period_s)
        if not (math.isfinite(self.replan_period_s) and self.replan_period_s > 0.0):
            raise ValueError(f"replan_period_s must be finite and > 0, got {self.replan_period_s}")
        self.deterministic_sampler = bool(self.deterministic_sampler)
        self.path_table_capacity = int(self.path_table_capacity)
        if self.path_table_capacity < 1:
            raise ValueError(f"path_table_capacity must be >= 1, got {self.path_table_capacity}")
        self.path_max_waypoints = int(self.path_max_waypoints)
        if self.path_max_waypoints < 4:
            raise ValueError(f"path_max_waypoints must be >= 4, got {self.path_max_waypoints}")
        self.path_max_obs = int(self.path_max_obs)
        if self.path_max_obs < 0:
            raise ValueError(f"path_max_obs must be >= 0, got {self.path_max_obs}")
        self.ramp_iters = int(self.ramp_iters)
        if self.ramp_iters < 0:
            raise ValueError(f"ramp_iters must be >= 0, got {self.ramp_iters}")


@dataclass(frozen=True)
class Gen2MixedCmdRatios:
    """Instantaneous Gen 2+ per-env mixture ratios evaluated at training progress ``u in [0, 1]``."""

    progress: float
    learned_path_ratio: float
    boundary_explore_ratio: float
    retarget_stop_ratio: float
    ramp_alpha: float = 1.0


def compute_gen2_mixed_cmd_ratios(
    progress: float,
    cfg: Gen2MixedCmdCfg | None = None,
    *,
    iteration: int | None = None,
    total_iterations: int | None = None,
) -> Gen2MixedCmdRatios:
    """Pure deterministic scheduler for Gen 2+ 70/20/10 mixed-command ratios (Decision D2).

    Validates that target ratios sum to ``1.0`` and strictly enforces Triple Anti-Collapse Lock #1
    (``boundary_explore_ratio >= min_boundary_explore_ratio > 0``) across all ``progress in [0, 1]``
    including ``progress = 1.0`` (boundary exploration NEVER anneals to 0).

    When ``cfg.ramp_iters > 0`` or ``cfg.ramp_fraction > 0``, ``learned_path_ratio`` ramps smoothly
    from ``0.0`` to ``cfg.learned_path_ratio`` via a cosine curve while surplus probability stays
    in ``boundary_explore_ratio`` (keeping ``boundary_explore_ratio >= min_boundary_explore_ratio``).
    """
    p_raw = float(progress)
    if not math.isfinite(p_raw):
        raise ValueError(f"progress must be finite, got {progress}")
    u = min(1.0, max(0.0, p_raw))

    c = Gen2MixedCmdCfg() if cfg is None else cfg
    l_tgt, _b_tgt, r_tgt, b_floor = _validate_gen2_ratios(
        c.learned_path_ratio,
        c.boundary_explore_ratio,
        c.retarget_stop_ratio,
        c.min_boundary_explore_ratio,
    )
    ramp_iters = int(c.ramp_iters)
    if ramp_iters < 0:
        raise ValueError(f"ramp_iters must be >= 0, got {ramp_iters}")
    ramp_frac = float(c.ramp_fraction)
    if not (math.isfinite(ramp_frac) and 0.0 <= ramp_frac <= 1.0):
        raise ValueError(f"ramp_fraction must be finite and in [0, 1], got {ramp_frac}")

    if ramp_iters > 0:
        if iteration is not None:
            u_ramp = min(1.0, max(0.0, float(iteration) / float(ramp_iters)))
        elif total_iterations is not None and int(total_iterations) > 0:
            u_ramp = min(1.0, max(0.0, u * float(int(total_iterations)) / float(ramp_iters)))
        elif ramp_frac > 0.0:
            u_ramp = min(1.0, max(0.0, u / ramp_frac))
        else:
            u_ramp = u
    elif ramp_frac > 0.0:
        u_ramp = min(1.0, max(0.0, u / ramp_frac))
    else:
        u_ramp = 1.0

    alpha = 1.0 if u_ramp >= 1.0 else _smooth_cosine(u_ramp, 0.0, 1.0)
    learned = l_tgt * alpha
    retarget_stop = r_tgt
    boundary = 1.0 - learned - retarget_stop

    # Defensive anti-collapse guard against floating-point drift.
    if boundary < b_floor:
        boundary = b_floor
        rem = max(0.0, 1.0 - boundary)
        lr_sum = learned + retarget_stop
        if lr_sum > 0.0:
            scale = rem / lr_sum
            learned *= scale
            retarget_stop *= scale
        else:
            learned = 0.0
            retarget_stop = rem
        boundary = 1.0 - learned - retarget_stop

    return Gen2MixedCmdRatios(
        progress=u,
        learned_path_ratio=float(learned),
        boundary_explore_ratio=float(boundary),
        retarget_stop_ratio=float(retarget_stop),
        ramp_alpha=float(alpha),
    )
