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
