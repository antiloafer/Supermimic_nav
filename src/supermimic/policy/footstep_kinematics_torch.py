"""Shared PyTorch K-step footstep encoding, squashing, duration quantization & kinematics projection.

Zero ``mjlab`` and zero ``mujoco`` imports at top level so training, ego-vision planner,
and unit tests can import these primitives without initializing MuJoCo.
"""

from __future__ import annotations

import math

import torch

from supermimic.planner.footstep_sampler_np import (
    SAMPLER_ACTIVE_U1_SLICE,
    SAMPLER_CONT_HALF,
    SAMPLER_CONT_MID,
    SAMPLER_CONT_PARAM_DIM,
    SAMPLER_DEFAULT_LOG_STD_MAX,
    SAMPLER_DEFAULT_LOG_STD_MIN,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    SAMPLER_STEP_DT,
    SAMPLER_T_TICK_MAX,
    SAMPLER_T_TICK_MIN,
    compute_sampler_raw_output_dim,
)
from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
)

_PROJ_SAFETY_EPS: float = 1.5e-6


def extract_landability_obs_core_torch(obs_state: torch.Tensor) -> torch.Tensor:
    """Extract 29-D ``obs_state_core`` for ``LandabilityHead`` from 34-D or 40-D ``obs_state``."""
    if obs_state.ndim < 1 or obs_state.shape[-1] not in (
        SAMPLER_OBS_STATE_DIM,
        SAMPLER_OBS_STATE_WITH_XI_DIM,
    ):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {tuple(obs_state.shape)}."
        )
    return torch.cat(
        [
            obs_state[..., : SAMPLER_ACTIVE_U1_SLICE.start],
            obs_state[..., SAMPLER_ACTIVE_U1_SLICE.stop : SAMPLER_OBS_STATE_DIM],
        ],
        dim=-1,
    )


def split_raw_sampler_output_torch(
    raw_output: torch.Tensor,
    *,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split raw ``(..., D)`` tensor into ``(pi_logits, mu, log_std, stop_logits, first_swing_logit)``."""
    m = int(num_modes)
    k = int(horizon_steps)
    expected = compute_sampler_raw_output_dim(m, k)
    if raw_output.ndim < 1 or raw_output.shape[-1] != expected:
        raise ValueError(
            f"Expected raw_output trailing dim {expected} for (M={m}, K={k}), "
            f"got shape {tuple(raw_output.shape)}."
        )
    lead = raw_output.shape[:-1]
    n_cont = m * k * SAMPLER_CONT_PARAM_DIM * 2
    n_stop = m * k
    idx_cont_end = m + n_cont
    idx_stop_end = idx_cont_end + n_stop

    pi_logits = raw_output[..., :m]
    cont = raw_output[..., m:idx_cont_end].reshape(*lead, m, k, SAMPLER_CONT_PARAM_DIM, 2)
    mu = cont[..., 0]
    log_std = cont[..., 1].clamp(min=float(log_std_min), max=float(log_std_max))
    stop_logits = raw_output[..., idx_cont_end:idx_stop_end].reshape(*lead, m, k, 1)
    first_swing_logit = raw_output[..., idx_stop_end : idx_stop_end + 1]
    return pi_logits, mu, log_std, stop_logits, first_swing_logit


def pretanh_to_physical_torch(
    z: torch.Tensor,
    sign_y: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable ``tanh`` squash from pre-tanh ``(..., 4)`` to ``planner/types.py`` bounds."""
    if z.ndim < 1 or z.shape[-1] != SAMPLER_CONT_PARAM_DIM:
        raise ValueError(
            f"Expected pre-tanh trailing dim {SAMPLER_CONT_PARAM_DIM}, got shape {tuple(z.shape)}."
        )
    mid = z.new_tensor(SAMPLER_CONT_MID)
    half = z.new_tensor(SAMPLER_CONT_HALF)
    out = mid + half * torch.tanh(z)
    if sign_y is None:
        return out
    sy = (
        sign_y.to(device=z.device, dtype=z.dtype)
        if isinstance(sign_y, torch.Tensor)
        else z.new_tensor(float(sign_y))
    )
    lead = torch.broadcast_shapes(out.shape[:-1], sy.shape)
    out_b = out.expand(*lead, SAMPLER_CONT_PARAM_DIM)
    sy_b = sy.expand(lead)
    dx = out_b[..., 0]
    dy = out_b[..., 1] * sy_b
    dpsi = out_b[..., 2] * sy_b
    t_k = out_b[..., 3]
    return torch.stack([dx, dy, dpsi, t_k], dim=-1)


def physical_to_pretanh_torch(
    steps: torch.Tensor,
    sign_y: float | torch.Tensor | None = None,
    *,
    eps: float = 1.0e-5,
) -> torch.Tensor:
    """Exact inverse of :func:`pretanh_to_physical_torch` with safe ``atanh`` clip ``1 - eps``."""
    if steps.ndim < 1 or steps.shape[-1] != SAMPLER_CONT_PARAM_DIM:
        raise ValueError(
            f"Expected steps trailing dim {SAMPLER_CONT_PARAM_DIM}, got shape {tuple(steps.shape)}."
        )
    eps_f = float(eps)
    if not (0.0 < eps_f < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}.")

    orig_dtype = steps.dtype
    arr = steps.to(dtype=torch.float64)
    dpsi_w = torch.atan2(torch.sin(arr[..., 2]), torch.cos(arr[..., 2]))
    if sign_y is not None:
        sy = (
            sign_y.to(device=steps.device, dtype=torch.float64)
            if isinstance(sign_y, torch.Tensor)
            else torch.tensor(float(sign_y), device=steps.device, dtype=torch.float64)
        )
        lead = torch.broadcast_shapes(arr.shape[:-1], sy.shape)
        arr_b = arr.expand(*lead, SAMPLER_CONT_PARAM_DIM)
        dpsi_b = dpsi_w.expand(lead)
        sy_b = sy.expand(lead)
        signed = torch.stack(
            [arr_b[..., 0], sy_b * arr_b[..., 1], sy_b * dpsi_b, arr_b[..., 3]],
            dim=-1,
        )
    else:
        signed = torch.stack([arr[..., 0], arr[..., 1], dpsi_w, arr[..., 3]], dim=-1)

    mid = torch.tensor(SAMPLER_CONT_MID, device=steps.device, dtype=torch.float64)
    half = torch.tensor(SAMPLER_CONT_HALF, device=steps.device, dtype=torch.float64)
    lim = 1.0 - eps_f
    u = ((signed - mid) / half).clamp(-lim, lim)
    return torch.atanh(u).to(dtype=orig_dtype)


def quantize_step_duration_torch(
    t_k: torch.Tensor,
    *,
    dt: float = SAMPLER_STEP_DT,
    tick_min: int = SAMPLER_T_TICK_MIN,
    tick_max: int = SAMPLER_T_TICK_MAX,
) -> torch.Tensor:
    """Quantize continuous ``T_k`` onto integer ``dt = 0.02 s`` ticks ``[15, 27]`` (``[0.30, 0.54] s``)."""
    dt_f = float(dt)
    ticks = torch.round(t_k.to(dtype=torch.float64) / dt_f).clamp(
        min=float(int(tick_min)), max=float(int(tick_max))
    )
    return (ticks * dt_f).to(dtype=t_k.dtype)


def infer_phi_from_timing_torch(timing: torch.Tensor) -> torch.Tensor:
    """Infer swing phase ``phi in [0, 1]`` from ``timing = [sin(pi * phi), cos(pi * phi), T_rem]``."""
    if timing.ndim < 1 or timing.shape[-1] != 3:
        raise ValueError(f"Expected timing trailing dim 3, got shape {tuple(timing.shape)}.")
    t64 = timing.to(dtype=torch.float64)
    sin_p = t64[..., 0].clamp(0.0, 1.0)
    cos_p = t64[..., 1]
    phi = (torch.atan2(sin_p, cos_p) / math.pi).clamp(0.0, 1.0)
    return phi.to(dtype=timing.dtype)


def infer_mode_from_emode_torch(e_mode: torch.Tensor) -> torch.Tensor:
    """Infer integer mode ``{0: L-swing, 1: R-swing, 2: DS-stop}`` from one-hot ``e_mode (..., 3)``."""
    if e_mode.ndim < 1 or e_mode.shape[-1] != 3:
        raise ValueError(f"Expected e_mode trailing dim 3, got shape {tuple(e_mode.shape)}.")
    return torch.argmax(e_mode, dim=-1).to(dtype=torch.int64)


def compute_swing_sign_schedule_torch(
    mode: torch.Tensor,
    first_swing_is_left: torch.Tensor,
    *,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return alternating swing-foot lateral sign schedule ``(..., K)`` in ``{+1.0, -1.0}``."""
    k = int(horizon_steps)
    if k < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    dev = mode.device
    m_t = mode.to(dtype=torch.int64)
    fs_t = first_swing_is_left.to(device=dev, dtype=torch.bool)
    lead = torch.broadcast_shapes(m_t.shape, fs_t.shape)
    m_b = m_t.expand(lead)
    fs_b = fs_t.expand(lead)

    ones = torch.ones(lead, device=dev, dtype=dtype)
    neg_ones = -ones
    ds_sign = torch.where(fs_b, ones, neg_ones)
    s0 = torch.where(
        m_b == MODE_LEFT_SWING,
        ones,
        torch.where(m_b == MODE_RIGHT_SWING, neg_ones, ds_sign),
    )
    alt = torch.where(
        (torch.arange(k, device=dev) % 2) == 0,
        torch.ones(k, device=dev, dtype=dtype),
        torch.full((k,), -1.0, device=dev, dtype=dtype),
    )
    return s0.unsqueeze(-1) * alt


def project_steps_kinematics_torch(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: float | torch.Tensor,
    *,
    rev_min: float = G1_MIN_ANTI_CROSSOVER_Y,
    ell_limit: float = G1_ELLIPSOID_LIMIT,
    safety_eps: float = _PROJ_SAFETY_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless vectorized projection onto G1 box ∩ reverse ``F_land`` ∩ ``1.35`` ellipsoid.

    Computed internally in ``float64`` (cast back to ``dx.dtype``) so it matches
    ``project_steps_kinematics_np`` bit-for-bit and matches ``clamp_u1_local_np`` to ``< 1e-5``
    while keeping all ``float32`` outputs strictly valid under ``check_step_kinematics_batch_np``.
    """
    dev = dx.device
    out_dtype = dx.dtype
    sy_t = (
        sign_y.to(device=dev, dtype=torch.float64)
        if isinstance(sign_y, torch.Tensor)
        else torch.tensor(float(sign_y), device=dev, dtype=torch.float64)
    )
    dx_b, dy_b, dpsi_b, sy = torch.broadcast_tensors(
        dx.to(dtype=torch.float64),
        dy.to(device=dev, dtype=torch.float64),
        dpsi.to(device=dev, dtype=torch.float64),
        sy_t,
    )

    eps = float(safety_eps)
    rev_m = float(rev_min)
    rev_target = rev_m + eps
    ell_lim = float(ell_limit)

    yaw_w = torch.atan2(torch.sin(dpsi_b), torch.cos(dpsi_b))
    dx_c = dx_b.clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_out = (sy * dy_b).clamp(G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    yaw = sy * (sy * yaw_w).clamp(-G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD)

    # 1. Reverse F_land anti-crossover projection onto box ∩ half-space.
    c_y = torch.cos(yaw)
    s_signed = sy * torch.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx_c
    viol_rev = lat_rev < rev_m
    deficit = (rev_target - lat_rev).clamp(min=0.0)
    dy_cand = dy_out + deficit * c_y
    dx_cand = dx_c - deficit * s_signed

    hit_hi_y = dy_cand > G1_MAX_LATERAL_Y
    hit_lo_x = (~hit_hi_y) & (dx_cand < -G1_MAX_DX_BWD)
    hit_hi_x = (~hit_hi_y) & (~hit_lo_x) & (dx_cand > G1_MAX_DX_FWD)

    s_nz = s_signed.abs() > 1.0e-12
    s_safe = torch.where(s_nz, s_signed, torch.ones_like(s_signed))
    dx_hi_y = torch.where(s_nz, (c_y * G1_MAX_LATERAL_Y - rev_target) / s_safe, dx_cand)

    dy_f = torch.where(
        hit_hi_y,
        torch.full_like(dy_cand, G1_MAX_LATERAL_Y),
        torch.where(
            hit_lo_x,
            (rev_target + s_signed * (-G1_MAX_DX_BWD)) / c_y,
            torch.where(hit_hi_x, (rev_target + s_signed * G1_MAX_DX_FWD) / c_y, dy_cand),
        ),
    )
    dx_f = torch.where(
        hit_hi_y,
        dx_hi_y,
        torch.where(
            hit_lo_x,
            torch.full_like(dx_cand, -G1_MAX_DX_BWD),
            torch.where(hit_hi_x, torch.full_like(dx_cand, G1_MAX_DX_FWD), dx_cand),
        ),
    )
    dx_f = dx_f.clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_f = dy_f.clamp(G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    dx_c = torch.where(viol_rev, dx_f, dx_c)
    dy_out = torch.where(viol_rev, dy_f, dy_out)

    # 2. Coupled reachability ellipsoid shrink toward neutral stance (0, sign_y * 0.24, 0).
    dx_lim = torch.where(
        dx_c >= 0.0,
        torch.full_like(dx_c, G1_MAX_DX_FWD),
        torch.full_like(dx_c, G1_MAX_DX_BWD),
    )
    dy_off = dy_out - G1_NOMINAL_STANCE_WIDTH
    ell = (dx_c / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
    ell_target = ell_lim * (1.0 - eps) * (1.0 - eps)
    over_ell = ell > ell_target
    safe_ell = torch.where(over_ell, ell, torch.full_like(ell, max(ell_target, 1.0e-12)))
    scale = torch.sqrt(ell_target / safe_ell)
    dx_c = torch.where(over_ell, dx_c * scale, dx_c)
    dy_out = torch.where(over_ell, G1_NOMINAL_STANCE_WIDTH + dy_off * scale, dy_out)
    yaw = torch.where(over_ell, yaw * scale, yaw)

    # 3. Monotone safety pass toward nominal lateral width (0.24) and |dx| -> 0.
    c_y = torch.cos(yaw)
    s_signed = sy * torch.sin(yaw)
    lat_rev2 = c_y * dy_out - s_signed * dx_c
    need_dy = (lat_rev2 < rev_m) & (dy_out < G1_NOMINAL_STANCE_WIDTH)
    dy_need = ((rev_target + s_signed * dx_c) / c_y).clamp(max=G1_NOMINAL_STANCE_WIDTH)
    dy_out = torch.where(need_dy, torch.maximum(dy_out, dy_need), dy_out)

    lat_rev3 = c_y * dy_out - s_signed * dx_c
    s_nz2 = s_signed.abs() > 1.0e-12
    s_safe2 = torch.where(s_nz2, s_signed, torch.ones_like(s_signed))
    need_dx = (lat_rev3 < rev_m) & s_nz2
    dx_fix = ((c_y * dy_out - rev_target) / s_safe2).clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dx_c = torch.where(need_dx, dx_fix, dx_c)

    return (
        dx_c.to(dtype=out_dtype),
        (sy * dy_out).to(dtype=out_dtype),
        yaw.to(dtype=out_dtype),
    )


__all__ = [
    "compute_swing_sign_schedule_torch",
    "extract_landability_obs_core_torch",
    "infer_mode_from_emode_torch",
    "infer_phi_from_timing_torch",
    "physical_to_pretanh_torch",
    "pretanh_to_physical_torch",
    "project_steps_kinematics_torch",
    "quantize_step_duration_torch",
    "split_raw_sampler_output_torch",
]
