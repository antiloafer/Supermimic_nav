"""Omnidirectional 3-axis velocity command sampler (313 feasible bins, 4-stage curriculum,
symmetry-locked adaptive hard-bin mining) and ``OmniVelocityMotionCommand`` (``mjlab`` ``CommandTerm``).

Exposes the exact ``MultiClipMotionCommand`` attribute interface (``goal``, ``body_pos_w``, ``body_quat_w``,
``body_lin_vel_w``, ``body_ang_vel_w``, ``root_pos_w``, ``root_quat_w``, ``robot_*``, ``frame``, ``clip_end``)
plus omnidirectional velocity tracking fields:
  * ``cmd_raw``     (N, 3) active raw setpoint ``(vx_raw, vy_raw, wz_raw)``
  * ``cmd_vel``     (N, 3) filtered feasible target ``(vx*, vy*, wz*)``
  * ``walk_mask``   (N,)   ``m_walk`` in ``{0.0, 1.0}``
  * ``c_cmd``       (N, 12) ``[v*_t(3), v*_{t+5}(3), dv*_t(3), sin(phi), cos(phi), m_walk]``
  * ``ema_vel_err`` (N, 3) causal EMA velocity residual (alpha = 0.08) for drift elimination & Critic
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

from supermimic.data.vel_command_filter import (
    VX_MAX,
    VX_MIN,
    VY_MAX,
    WZ_MAX,
    VelCommandFilterTorch,
    VelFilterStateTorch,
    project_feasible_vel_torch,
)
from supermimic.data.vel_synthesizer import (
    FUTURE_FRAMES_DEFAULT,
    HorizonSynthRollout,
    SynthStateTorch,
    VelocityMotionSynthesizerTorch,
    build_omni_index,
)
from supermimic.envs.mdp.commands import VISITS_SATURATED, achievable_return
from supermimic.envs.mdp.motion_library import MotionLibrary

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


NUM_VOXEL_BINS: int = 312
STAND_BIN_INDEX: int = 312
NUM_FEASIBLE_BINS: int = 313  # 312 feasible (vx, vy, wz) voxels + 1 STAND bin


def cap_per_bin(dist: torch.Tensor, cap: float = 0.03, iters: int = 40) -> torch.Tensor:
    """Water-fill probability vector ``dist (B,)`` so no single bin exceeds ``cap`` (symmetry-preserving)."""
    B = int(dist.numel())
    if cap <= 0.0 or cap * B <= 1.0:
        return dist / dist.sum().clamp_min(1.0e-30)
    p = dist / dist.sum().clamp_min(1.0e-30)
    capped = torch.zeros(B, dtype=torch.bool, device=dist.device)
    for _ in range(iters):
        over = (p > cap * (1.0 + 1.0e-6)) & ~capped
        if not bool(over.any()):
            break
        capped |= over
        free_mass = p[~capped].sum()
        if float(free_mass) <= 0.0:
            break
        p = torch.where(capped, torch.full_like(p, cap), p * ((1.0 - cap * capped.float().sum()) / free_mass))
    return p / p.sum().clamp_min(1.0e-30)


def _build_313_feasible_grid() -> dict[str, np.ndarray]:
    """Construct the exact 312 symmetric feasible voxels on (11 x 6 x 6) + STAND bin = 313 bins."""
    vx_edges = np.linspace(VX_MIN, VX_MAX, 12, dtype=np.float64)  # 11 bins, width 0.20
    vy_edges = np.linspace(-VY_MAX, VY_MAX, 7, dtype=np.float64)  # 6 bins, width 0.20 (symmetric)
    wz_edges = np.linspace(-WZ_MAX, WZ_MAX, 7, dtype=np.float64)  # 6 bins, width 0.5333 (symmetric)

    cx = 0.5 * (vx_edges[:-1] + vx_edges[1:])[:, None, None]  # (11,1,1)
    cy = 0.5 * (vy_edges[:-1] + vy_edges[1:])[None, :, None]  # (1,6,1)
    cw = 0.5 * (wz_edges[:-1] + wz_edges[1:])[None, None, :]  # (1,1,6)

    vx_lim = np.where(cx >= 0.0, VX_MAX, -VX_MIN)
    ell = (cx / vx_lim) ** 2 + (cy / VY_MAX) ** 2
    cent = np.hypot(cx, cy) * np.abs(cw)
    # Note: both ell and cent depend only on |cy| and |cw|, so every mirror pair (ix, 5-iy, 5-iw) has
    # bit-identical (ell, cent) scores, guaranteeing exact L-R symmetry of the selected 312 voxels!
    score = np.maximum(ell / 1.05, cent / 1.34)
    flat_scores = score.reshape(-1)
    # Select voxels strictly feasible at cell overlap tolerance; calibrate threshold if needed for exact 312.
    mask = (ell <= 1.05) & (cent <= 1.34)
    if int(mask.sum()) != NUM_VOXEL_BINS:
        # Rank symmetric mirror pairs by combined constraint score so count is always exact 312 and symmetric.
        pair_scores = []
        used = np.zeros((11, 6, 6), dtype=bool)
        for ix in range(11):
            for iy in range(6):
                for iw in range(6):
                    if used[ix, iy, iw]:
                        continue
                    miy, miw = 5 - iy, 5 - iw
                    used[ix, iy, iw] = True
                    used[ix, miy, miw] = True
                    # Each (iy, iw) with 6 even bins has a distinct mirror partner (miy != iy, miw != iw -> size 2)!
                    pair_scores.append((float(score[ix, iy, iw]), ix, iy, iw, miy, miw))
        pair_scores.sort(key=lambda x: x[0])
        mask = np.zeros((11, 6, 6), dtype=bool)
        for _, ix, iy, iw, miy, miw in pair_scores[: NUM_VOXEL_BINS // 2]:
            mask[ix, iy, iw] = True
            mask[ix, miy, miw] = True

    coords = np.argwhere(mask)  # (312, 3)
    assert coords.shape == (NUM_VOXEL_BINS, 3), coords.shape

    coord_to_bin = np.full((11, 6, 6), -1, dtype=np.int64)
    bin_lo = np.zeros((NUM_FEASIBLE_BINS, 3), dtype=np.float32)
    bin_hi = np.zeros((NUM_FEASIBLE_BINS, 3), dtype=np.float32)
    for b, (ix, iy, iw) in enumerate(coords.tolist()):
        coord_to_bin[ix, iy, iw] = b
        bin_lo[b] = [vx_edges[ix], vy_edges[iy], wz_edges[iw]]
        bin_hi[b] = [vx_edges[ix + 1], vy_edges[iy + 1], wz_edges[iw + 1]]

    # STAND bin (index 312)
    bin_lo[STAND_BIN_INDEX] = [0.0, 0.0, 0.0]
    bin_hi[STAND_BIN_INDEX] = [0.0, 0.0, 0.0]

    mirror_bin = np.empty(NUM_FEASIBLE_BINS, dtype=np.int64)
    for b, (ix, iy, iw) in enumerate(coords.tolist()):
        mb = int(coord_to_bin[ix, 5 - iy, 5 - iw])
        assert mb >= 0, (ix, iy, iw)
        mirror_bin[b] = mb
    mirror_bin[STAND_BIN_INDEX] = STAND_BIN_INDEX
    assert np.array_equal(mirror_bin[mirror_bin], np.arange(NUM_FEASIBLE_BINS))

    return {
        "vx_edges": vx_edges.astype(np.float32),
        "vy_edges": vy_edges.astype(np.float32),
        "wz_edges": wz_edges.astype(np.float32),
        "coord_to_bin": coord_to_bin,
        "bin_lo": bin_lo,
        "bin_hi": bin_hi,
        "mirror_bin": mirror_bin,
    }


class AdaptiveOmniCommandSampler:
    """4-stage curriculum & symmetry-locked failure-aware sampler over 313 feasible command bins."""

    STAGE_MILESTONES: tuple[int, int, int] = (50_000, 130_000, 230_000)

    def __init__(
        self,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        stage: int = 1,
        softmax_temp: float = 15.0,
        ema_alpha: float = 0.05,
        memory_alpha: float = 0.01,
        bin_cap: float = 0.03,
        g_max: float = 10.0,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_bins = NUM_FEASIBLE_BINS
        self.stand_bin = STAND_BIN_INDEX
        self.stage = int(np.clip(stage, 1, 4))
        self.softmax_temp = float(softmax_temp)
        self.ema_alpha = float(ema_alpha)
        self.memory_alpha = float(memory_alpha)
        self.bin_cap = float(bin_cap)
        self.g_max = float(g_max)

        grid = _build_313_feasible_grid()
        self.vx_edges = torch.as_tensor(grid["vx_edges"], device=self.device, dtype=dtype)
        self.vy_edges = torch.as_tensor(grid["vy_edges"], device=self.device, dtype=dtype)
        self.wz_edges = torch.as_tensor(grid["wz_edges"], device=self.device, dtype=dtype)
        self.coord_to_bin = torch.as_tensor(grid["coord_to_bin"], device=self.device, dtype=torch.long)
        self.bin_lo = torch.as_tensor(grid["bin_lo"], device=self.device, dtype=dtype)
        self.bin_hi = torch.as_tensor(grid["bin_hi"], device=self.device, dtype=dtype)
        self.bin_center = 0.5 * (self.bin_lo + self.bin_hi)
        self.mirror_bin_idx = torch.as_tensor(grid["mirror_bin"], device=self.device, dtype=torch.long)

        self.difficulty = torch.zeros(self.num_bins, device=self.device, dtype=dtype)
        self.memory = torch.full((self.num_bins,), 1.0 / self.num_bins, device=self.device, dtype=dtype)
        self.visits = torch.zeros(self.num_bins, device=self.device, dtype=torch.int32)

    def reset_state(self) -> None:
        self.difficulty.zero_()
        self.memory.fill_(1.0 / self.num_bins)
        self.visits.zero_()

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "difficulty": self.difficulty.clone(),
            "memory": self.memory.clone(),
            "visits": self.visits.clone(),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if "stage" in sd:
            self.stage = int(sd["stage"])
        if "difficulty" in sd and sd["difficulty"].shape[0] == self.num_bins:
            self.difficulty.copy_(sd["difficulty"].to(self.device, self.dtype))
        if "memory" in sd and sd["memory"].shape[0] == self.num_bins:
            self.memory.copy_(sd["memory"].to(self.device, self.dtype))
        if "visits" in sd and sd["visits"].shape[0] == self.num_bins:
            self.visits.copy_(sd["visits"].to(self.device, torch.int32))

    def set_stage(self, stage: int) -> int:
        self.stage = int(np.clip(stage, 1, 4))
        return self.stage

    def maybe_advance_stage(
        self,
        iteration: int,
        survival_rate: float | None = None,
        lin_rmse: float | None = None,
        yaw_rmse: float | None = None,
    ) -> int:
        """Advance curriculum stage when iteration milestone AND optional quality gates are satisfied."""
        m1, m2, m3 = self.STAGE_MILESTONES
        sched_stage = 1 if iteration < m1 else (2 if iteration < m2 else (3 if iteration < m3 else 4))
        if sched_stage <= self.stage:
            return self.stage
        metrics_ok = True
        if survival_rate is not None:
            thr_surv = 0.96 if self.stage == 1 else 0.95
            metrics_ok = metrics_ok and (survival_rate >= thr_surv)
        if lin_rmse is not None:
            thr_lin = 0.08 if self.stage == 1 else 0.09
            metrics_ok = metrics_ok and (lin_rmse <= thr_lin)
        if yaw_rmse is not None and self.stage == 1:
            metrics_ok = metrics_ok and (yaw_rmse <= 0.12)
        if metrics_ok:
            self.stage = min(self.stage + 1, sched_stage)
        return self.stage

    def bin_of_cmd(self, c_raw: torch.Tensor) -> torch.Tensor:
        """Map command ``(N, 3)`` to its feasible bin index in ``0..312``."""
        is_stand = (c_raw[:, 0].abs() < 0.06) & (c_raw[:, 1].abs() < 0.05) & (c_raw[:, 2].abs() < 0.10)
        ix = ((c_raw[:, 0] - VX_MIN) / (VX_MAX - VX_MIN) * 11.0).floor().long().clamp(0, 10)
        iy = ((c_raw[:, 1] + VY_MAX) / (2.0 * VY_MAX) * 6.0).floor().long().clamp(0, 5)
        iw = ((c_raw[:, 2] + WZ_MAX) / (2.0 * WZ_MAX) * 6.0).floor().long().clamp(0, 5)
        b = self.coord_to_bin[ix, iy, iw]
        # Any corner outside the 312 mask snaps to nearest voxel center.
        outside = b < 0
        if bool(outside.any()):
            vox_centers = self.bin_center[:NUM_VOXEL_BINS]  # (312, 3)
            diff = c_raw[outside, None, :] - vox_centers[None, :, :]
            nearest = (diff * diff).sum(-1).argmin(dim=-1)
            b = b.clone()
            b[outside] = nearest
        return torch.where(is_stand, torch.full_like(b, STAND_BIN_INDEX), b)

    def hard_distribution(self, active_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Symmetry-preserved water-filled softmax difficulty distribution ``p_hard (313,)``."""
        logits = self.softmax_temp * self.difficulty
        if active_mask is not None:
            logits = torch.where(active_mask, logits, torch.full_like(logits, -1.0e9))
        raw = torch.softmax(logits, dim=0)
        if active_mask is not None:
            raw = raw * active_mask.to(raw.dtype)
        capped = cap_per_bin(raw, cap=self.bin_cap)
        # Guarantee exact L-R floating-point symmetry.
        capped = 0.5 * (capped + capped[self.mirror_bin_idx])
        return capped / capped.sum().clamp_min(1.0e-30)

    def update_stats(
        self,
        bin_ids: torch.Tensor,
        norm_returns: torch.Tensor,
        vel_rmses: torch.Tensor | None = None,
        fell: torch.Tensor | None = None,
    ) -> None:
        """Update bin difficulty with count-warmstarted EMA and enforce exact mirror twin symmetry."""
        if bin_ids.numel() == 0:
            return
        b = bin_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        g_norm = norm_returns.to(device=self.device, dtype=self.dtype).reshape(-1)
        ret_term = (1.0 - (g_norm / self.g_max).clamp(0.0, 1.0))
        err_term = torch.tanh(vel_rmses.to(self.device, self.dtype).reshape(-1)) if vel_rmses is not None else torch.zeros_like(ret_term)
        fall_term = fell.to(self.device, self.dtype).reshape(-1) if fell is not None else torch.zeros_like(ret_term)

        d_obs = 0.4 * ret_term + 0.4 * err_term + 0.6 * fall_term

        # Symmetrize observations across (b, mirror(b)) so single-sided outcomes update twin bins identically!
        bm = self.mirror_bin_idx[b]
        b_all = torch.cat([b, bm], dim=0)
        d_all = torch.cat([d_obs, d_obs], dim=0)

        sums = torch.zeros(self.num_bins, device=self.device, dtype=self.dtype).index_add_(0, b_all, d_all)
        cnts = torch.zeros(self.num_bins, device=self.device, dtype=self.dtype).index_add_(0, b_all, torch.ones_like(d_all))
        touched = cnts > 0
        if not bool(touched.any()):
            return
        mean_d = sums[touched] / cnts[touched]
        old = self.difficulty[touched]
        vis = self.visits[touched]
        alpha = torch.maximum(torch.full_like(mean_d, self.ema_alpha), 1.0 / (vis.to(self.dtype) + 1.0))
        self.difficulty[touched] = (1.0 - alpha) * old + alpha * mean_d
        self.visits[touched] = (vis + 1).clamp_max(VISITS_SATURATED)

        # Exact bitwise symmetry lock across mirror pairs.
        self.difficulty.copy_(0.5 * (self.difficulty + self.difficulty[self.mirror_bin_idx]))
        self.visits.copy_(torch.maximum(self.visits, self.visits[self.mirror_bin_idx]))

        p_hard = self.hard_distribution()
        self.memory.copy_((1.0 - self.memory_alpha) * self.memory + self.memory_alpha * p_hard)
        self.memory.copy_(0.5 * (self.memory + self.memory[self.mirror_bin_idx]))
        self.memory.div_(self.memory.sum().clamp_min(1.0e-30))

    def _sample_sym_uniform(self, lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(shape, device=self.device, dtype=self.dtype)

    def sample(
        self,
        n: int,
        prev_cmd_raw: torch.Tensor | None = None,
        dt: float = 0.02,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``n`` commands for the active curriculum stage -> ``(c_raw (n, 3), bin_ids (n,), hold_steps (n,))``."""
        if n == 0:
            return (
                torch.zeros(0, 3, device=self.device, dtype=self.dtype),
                torch.zeros(0, device=self.device, dtype=torch.long),
                torch.zeros(0, device=self.device, dtype=torch.long),
            )
        u_mode = torch.rand(n, device=self.device)
        c = torch.zeros(n, 3, device=self.device, dtype=self.dtype)

        if self.stage == 1:
            # Stage 1: 20% stand, 30% pure vx, 25% pure vy, 25% pure wz
            m_vx = (u_mode >= 0.20) & (u_mode < 0.50)
            m_vy = (u_mode >= 0.50) & (u_mode < 0.75)
            m_wz = u_mode >= 0.75
            c[:, 0] = torch.where(m_vx, self._sample_sym_uniform(-0.50, 1.00, (n,)), c[:, 0])
            c[:, 1] = torch.where(m_vy, self._sample_sym_uniform(-0.40, 0.40, (n,)), c[:, 1])
            c[:, 2] = torch.where(m_wz, self._sample_sym_uniform(-1.00, 1.00, (n,)), c[:, 2])
            hold_s = torch.full((n,), 5.0, device=self.device, dtype=self.dtype)

        elif self.stage == 2:
            # Stage 2: 12% stand, 33% 1-axis, 25% arc (vx,0,wz), 18% diag (vx,vy,0), 12% pivot-side (0,vy,wz)
            vx_s = self._sample_sym_uniform(-0.70, 1.25, (n,))
            vy_s = self._sample_sym_uniform(-0.55, 0.55, (n,))
            wz_s = self._sample_sym_uniform(-1.40, 1.40, (n,))
            m_1ax = (u_mode >= 0.12) & (u_mode < 0.45)
            ax_pick = torch.randint(0, 3, (n,), device=self.device)
            m_arc = (u_mode >= 0.45) & (u_mode < 0.70)
            m_diag = (u_mode >= 0.70) & (u_mode < 0.88)
            m_ps = u_mode >= 0.88

            c[:, 0] = torch.where((m_1ax & (ax_pick == 0)) | m_arc | m_diag, vx_s, c[:, 0])
            c[:, 1] = torch.where((m_1ax & (ax_pick == 1)) | m_diag | m_ps, vy_s, c[:, 1])
            c[:, 2] = torch.where((m_1ax & (ax_pick == 2)) | m_arc | m_ps, wz_s, c[:, 2])
            # Stage 2 tighter centripetal cap 1.0 m/s^2
            vxy = torch.hypot(c[:, 0], c[:, 1])
            wz_cap = torch.where(vxy > 1.0e-6, 1.00 / vxy.clamp_min(1.0e-6), torch.full_like(vxy, 1.40))
            c[:, 2] = torch.minimum(torch.maximum(c[:, 2], -wz_cap), wz_cap)
            hold_s = self._sample_sym_uniform(3.0, 5.0, (n,))

        else:
            # Stage 3 & 4: Stratified + Adaptive 313-bin mixture (50% stratified, 40% hard, 10% memory)
            # Stratified base distribution over 313 bins: 12% stand, 88% uniform over 312 voxels
            p_strat = torch.full((self.num_bins,), 0.88 / NUM_VOXEL_BINS, device=self.device, dtype=self.dtype)
            p_strat[STAND_BIN_INDEX] = 0.12
            p_hard = self.hard_distribution()
            p_mix = 0.50 * p_strat + 0.40 * p_hard + 0.10 * self.memory
            p_mix = p_mix / p_mix.sum().clamp_min(1.0e-30)

            b_drawn = torch.multinomial(p_mix, n, replacement=True)
            u_box = torch.rand(n, 3, device=self.device, dtype=self.dtype)
            c_bin = self.bin_lo[b_drawn] + u_box * (self.bin_hi[b_drawn] - self.bin_lo[b_drawn])
            c_bin = torch.where((b_drawn == STAND_BIN_INDEX).unsqueeze(-1), torch.zeros_like(c_bin), c_bin)

            # Explicit crisp 1-axis (20%) & 2-axis (28%) slices prevent cross-axis drift on pure joystick axes.
            vx_f = self._sample_sym_uniform(VX_MIN, VX_MAX, (n,))
            vy_f = self._sample_sym_uniform(-VY_MAX, VY_MAX, (n,))
            wz_f = self._sample_sym_uniform(-WZ_MAX, WZ_MAX, (n,))
            m_st = u_mode < 0.12
            m_1ax = (u_mode >= 0.12) & (u_mode < 0.32)
            ax_pick = torch.randint(0, 3, (n,), device=self.device)
            m_2ax = (u_mode >= 0.32) & (u_mode < 0.60)
            drop_pick = torch.randint(0, 3, (n,), device=self.device)
            m_bin = u_mode >= 0.60

            c1 = torch.stack(
                [
                    torch.where(ax_pick == 0, vx_f, torch.zeros_like(vx_f)),
                    torch.where(ax_pick == 1, vy_f, torch.zeros_like(vy_f)),
                    torch.where(ax_pick == 2, wz_f, torch.zeros_like(wz_f)),
                ],
                dim=-1,
            )
            c2 = torch.stack(
                [
                    torch.where(drop_pick == 0, torch.zeros_like(vx_f), vx_f),
                    torch.where(drop_pick == 1, torch.zeros_like(vy_f), vy_f),
                    torch.where(drop_pick == 2, torch.zeros_like(wz_f), wz_f),
                ],
                dim=-1,
            )
            c = torch.where(m_1ax.unsqueeze(-1), c1, c)
            c = torch.where(m_2ax.unsqueeze(-1), c2, c)
            c = torch.where(m_bin.unsqueeze(-1), c_bin, c)
            c = torch.where(m_st.unsqueeze(-1), torch.zeros_like(c), c)
            hold_s = self._sample_sym_uniform(2.5, 5.0, (n,))

            if self.stage == 4 and prev_cmd_raw is not None and prev_cmd_raw.shape[0] == n:
                # 20% agile transient drills: emergency stop or rapid axis sign reversal!
                do_rev = torch.rand(n, device=self.device) < 0.20
                prev_moving = prev_cmd_raw.abs().sum(dim=-1) > 0.15
                stop_vs_flip = torch.rand(n, device=self.device) < 0.35
                flipped = torch.stack([-0.75 * prev_cmd_raw[:, 0], -prev_cmd_raw[:, 1], -prev_cmd_raw[:, 2]], dim=-1)
                rev_cmd = torch.where(stop_vs_flip.unsqueeze(-1), torch.zeros_like(c), flipped)
                use_rev = do_rev & prev_moving
                c = torch.where(use_rev.unsqueeze(-1), rev_cmd, c)
                hold_s = torch.where(use_rev, self._sample_sym_uniform(1.5, 3.0, (n,)), hold_s)

        # Project all non-stand targets strictly onto Pi_F and zero tiny accidental deadzone draws unless intended stand.
        is_intended_stand = (c.abs().sum(dim=-1) < 1.0e-6)
        c_proj = project_feasible_vel_torch(c)
        c_final = torch.where(is_intended_stand.unsqueeze(-1), torch.zeros_like(c_proj), c_proj)
        bins = self.bin_of_cmd(c_final)
        hold_steps = (hold_s / dt).round().long().clamp_min(25)
        return c_final, bins, hold_steps


class OmniVelocityMotionCommand(CommandTerm):
    """Continuous 3-axis omnidirectional velocity CommandTerm driving ``VelocityMotionSynthesizerTorch``."""

    cfg: "OmniVelocityMotionCommandCfg"
    _env: "ManagerBasedRlEnv"

    def __init__(self, cfg: "OmniVelocityMotionCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )
        self.robot_root_body_index = self.robot.body_names.index(cfg.root_body_name)

        default_joint_pos = self.robot.data.default_joint_pos[0].detach()
        self._locked = tuple(cfg.locked_joint_ids)
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints, joint_slots

            slots = joint_slots(self.robot.joint_names)
            self._slots = torch.tensor(slots, dtype=torch.long, device=self.device)
            default_joint_pos = expand_joints(default_joint_pos, self._slots, 0.0)

        # Build compact MotionLibrary (retaining compatibility for any code reading cmd.library) + omni index.
        is_packed_pt = len(cfg.npz_files) == 1 and str(cfg.npz_files[0]).endswith(".pt")
        self.library = MotionLibrary(
            cfg.npz_files,
            cfg.body_names,
            default_joint_pos,
            device=self.device,
            compact=True if is_packed_pt else cfg.compact_library,
            store_dtype=torch.float16 if cfg.library_fp16 else torch.float32,
            zero_joints=self._locked if cfg.feasible_refs else (),
        )
        if is_packed_pt:
            pack = torch.load(cfg.npz_files[0], map_location="cpu", weights_only=False)
            if "bucket_table" in pack:
                idx_dict = pack
            else:
                idx_dict = build_omni_index(
                    self.library._ref,
                    self.library.clip_start.cpu().numpy(),
                    self.library.clip_len.cpu().numpy(),
                    default_joint_pos=default_joint_pos,
                )
        else:
            idx_dict = build_omni_index(
                self.library._ref,
                self.library.clip_start.cpu().numpy(),
                self.library.clip_len.cpu().numpy(),
                default_joint_pos=default_joint_pos,
            )

        n = self.num_envs
        self.cmd_filter = VelCommandFilterTorch(n, device=self.device, dt=env.step_dt)
        self.synth = VelocityMotionSynthesizerTorch(
            self.library._ref,
            idx_dict,
            num_envs=n,
            tracked_body_names=cfg.body_names,
            device=self.device,
            future_frames=cfg.future_frames,
            store_fp16=cfg.library_fp16,
        )
        self.sampler = AdaptiveOmniCommandSampler(
            device=self.device,
            stage=cfg.initial_curriculum_stage,
            g_max=cfg.g_max,
        )
        print(
            f"[INFO] OmniVelocityMotionCommand: {self.library.num_clips} clips, "
            f"{self.library.num_frames} frames, 313 cmd bins, stage={self.sampler.stage}"
        )

        self.cmd_raw = torch.zeros(n, 3, device=self.device)
        self.active_bin = torch.full((n,), STAND_BIN_INDEX, dtype=torch.long, device=self.device)
        self.steps_until_resample = torch.full((n,), 250, dtype=torch.long, device=self.device)
        self.ema_vel_err = torch.zeros(n, 3, device=self.device)
        self.clip_end = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.forced_cmd_raw: torch.Tensor | None = None
        self.forced_frame = torch.full((n,), -1, dtype=torch.long, device=self.device)

        # Initial step to populate cached goal / ref / bodies (caching pre-step state for imagination rollouts)
        self._pre_filter_state = self.cmd_filter.get_state()
        self._pre_synth_state = self.synth.get_state()
        self._c_cmd = self.cmd_filter.step(self.cmd_raw, step_phase=False)
        self._ref_71, self._g_kin, self._goal = self.synth.step(self._c_cmd, deterministic=True)
        self._bodies = self.synth.ref71_to_bodies(self._ref_71)
        self.body_pos_relative_w = torch.zeros(n, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(n, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # Per-command-segment return & RMSE tracking for AdaptiveOmniCommandSampler
        max_steps = min(int(math.ceil(env.cfg.episode_length_s / env.step_dt)) + 2, cfg.max_logged_steps)
        self.max_ep_steps = max_steps
        self.seg_rewards = torch.zeros(n, max_steps, device=self.device)
        self.seg_sq_err = torch.zeros(n, device=self.device)
        self.seg_len = torch.zeros(n, dtype=torch.long, device=self.device)
        self._gamma_pow = cfg.gamma ** torch.arange(max_steps, device=self.device, dtype=torch.float64)

        for k in (
            "error_anchor_pos",
            "error_anchor_rot",
            "error_body_pos",
            "error_body_rot",
            "error_joint_pos",
            "error_joint_vel",
            "error_lin_vel_xy",
            "error_ang_vel_z",
            "curriculum_stage",
            "episode_return_to_go",
        ):
            self.metrics[k] = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ Omni & legacy command properties

    @property
    def synthesizer(self) -> VelocityMotionSynthesizerTorch:
        return self.synth

    @property
    def frame(self) -> torch.Tensor:
        return self.synth.state.frame

    @property
    def goal(self) -> torch.Tensor:
        return self._goal

    @property
    def g_kin(self) -> torch.Tensor:
        return self._g_kin

    @property
    def c_cmd(self) -> torch.Tensor:
        return self._c_cmd

    @property
    def cmd_vel(self) -> torch.Tensor:
        return self._c_cmd[:, 0:3]

    @property
    def walk_mask(self) -> torch.Tensor:
        return self._c_cmd[:, 11]

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._ref_71[:, 7:36]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._ref_71[:, 42:71]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._bodies["pos_w"] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._bodies["quat_w"]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._bodies["lin_vel_w"]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._bodies["ang_vel_w"]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self._bodies["pos_w"][:, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self._bodies["quat_w"][:, self.motion_anchor_body_index]

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._ref_71[:, 0:3] + self._env.scene.env_origins

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self._ref_71[:, 3:7]

    # ------------------------------------------------------------------ Robot state accessors

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints

            return expand_joints(self.robot.data.joint_pos, self._slots, 0.0)
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints

            return expand_joints(self.robot.data.joint_vel, self._slots, 0.0)
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_root_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_root_body_index]

    @property
    def robot_root_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_root_body_index]

    # ------------------------------------------------------------------ Curriculum & checkpoint hooks

    def set_curriculum_stage(self, stage: int) -> int:
        return self.sampler.set_stage(stage)

    def update_curriculum(
        self,
        iteration: int,
        survival_rate: float | None = None,
        lin_rmse: float | None = None,
        yaw_rmse: float | None = None,
    ) -> int:
        return self.sampler.maybe_advance_stage(iteration, survival_rate=survival_rate, lin_rmse=lin_rmse, yaw_rmse=yaw_rmse)

    def reset_sampler_state(self) -> None:
        self.sampler.reset_state()

    def sampler_state(self) -> dict[str, Any]:
        sd = self.sampler.state_dict()
        return {
            "omni_sampler": sd,
            "bin_return": self.cfg.g_max * (1.0 - self.sampler.difficulty),
            "bin_memory": self.sampler.memory,
            "bin_visits": self.sampler.visits,
        }

    def load_sampler_state(self, ck: dict[str, Any]) -> str:
        if "omni_sampler" in ck:
            self.sampler.load_state_dict(ck["omni_sampler"])
            return f"omni sampler state loaded (stage={self.sampler.stage})"
        return "no omni_sampler in checkpoint; keeping fresh omni sampler"

    def _save_pre_state_sub(self, env_ids: torch.Tensor, st_f: VelFilterStateTorch, st_s: SynthStateTorch) -> None:
        pf = self._pre_filter_state
        pf.v[env_ids] = st_f.v
        pf.dv[env_ids] = st_f.dv
        pf.phi[env_ids] = st_f.phi
        pf.hold_count[env_ids] = st_f.hold_count
        pf.stand_locked[env_ids] = st_f.stand_locked
        ps = self._pre_synth_state
        ps.frame[env_ids] = st_s.frame
        ps.prev_frame[env_ids] = st_s.prev_frame
        ps.blend_rem[env_ids] = st_s.blend_rem
        ps.steps_on_clip[env_ids] = st_s.steps_on_clip
        ps.stand_alpha[env_ids] = st_s.stand_alpha
        ps.was_standing[env_ids] = st_s.was_standing
        ps.anchor_xy[env_ids] = st_s.anchor_xy
        ps.anchor_yaw[env_ids] = st_s.anchor_yaw

    def imagination_state(self) -> dict[str, torch.Tensor]:
        """Flat per-env dictionary of pre-step filter & synthesizer tensors for ``ReplayRecorder``."""
        pf = self._pre_filter_state
        ps = self._pre_synth_state
        return {
            "flt_v": pf.v,
            "flt_dv": pf.dv,
            "flt_phi": pf.phi,
            "flt_hold_count": pf.hold_count,
            "flt_stand_locked": pf.stand_locked,
            "syn_frame": ps.frame,
            "syn_prev_frame": ps.prev_frame,
            "syn_blend_rem": ps.blend_rem,
            "syn_steps_on_clip": ps.steps_on_clip,
            "syn_stand_alpha": ps.stand_alpha,
            "syn_was_standing": ps.was_standing,
            "syn_anchor_xy": ps.anchor_xy,
            "syn_anchor_yaw": ps.anchor_yaw,
        }

    @torch.no_grad()
    def imagination_rollout(
        self,
        start,
        horizon: int = 32,
        future_frames: int | None = None,
    ) -> HorizonSynthRollout:
        """Roll filter + ``VelocityMotionSynthesizerTorch`` ``horizon + 1`` steps ahead from ``StartBatch``."""
        dev = start.state.device
        n = start.state.shape[0]
        K = int(future_frames) if future_frames is not None else self.cfg.future_frames
        c_raw = start.cmd_raw if start.cmd_raw is not None else (
            start.c_cmd[:, 0:3] if start.c_cmd is not None else torch.zeros(n, 3, device=dev, dtype=start.state.dtype)
        )
        sd = start.synth_state
        if sd is not None and "flt_v" in sd and "syn_frame" in sd:
            st_f = VelFilterStateTorch(
                v=sd["flt_v"],
                dv=sd["flt_dv"],
                phi=sd["flt_phi"],
                hold_count=sd["flt_hold_count"],
                stand_locked=sd["flt_stand_locked"],
            )
            st_s = SynthStateTorch(
                frame=sd["syn_frame"],
                prev_frame=sd["syn_prev_frame"],
                blend_rem=sd["syn_blend_rem"],
                steps_on_clip=sd["syn_steps_on_clip"],
                stand_alpha=sd["syn_stand_alpha"],
                was_standing=sd["syn_was_standing"],
                anchor_xy=sd["syn_anchor_xy"],
                anchor_yaw=sd["syn_anchor_yaw"],
            )
        else:
            # Reconstruct filter & synth start state from start.c_cmd & start.frame when extra_state wasn't logged.
            cc = start.c_cmd if start.c_cmd is not None else torch.zeros(n, 12, device=dev, dtype=start.state.dtype)
            v0 = cc[:, 0:3]
            dv0 = cc[:, 6:9]
            phi0 = torch.remainder(torch.atan2(cc[:, 9], cc[:, 10]), 2.0 * math.pi)
            m_walk0 = cc[:, 11]
            locked0 = m_walk0 < 0.5
            hold0 = torch.where(locked0, torch.full((n,), 10, dtype=torch.int32, device=dev), torch.zeros(n, dtype=torch.int32, device=dev))
            st_f = VelFilterStateTorch(v=v0, dv=dv0, phi=phi0, hold_count=hold0, stand_locked=locked0)
            f0 = start.frame.clamp(0, self.library.num_frames - 1)
            st_s = SynthStateTorch(
                frame=f0,
                prev_frame=f0.clone(),
                blend_rem=torch.zeros(n, dtype=torch.long, device=dev),
                steps_on_clip=torch.full((n,), 25, dtype=torch.long, device=dev),
                stand_alpha=torch.where(locked0, torch.ones_like(m_walk0), torch.zeros_like(m_walk0)),
                was_standing=locked0.clone(),
                anchor_xy=start.state[:, 0:2].clone(),
                anchor_yaw=torch.zeros(n, device=dev, dtype=start.state.dtype),
            )
        return self.synth.rollout_horizon(
            st_s,
            st_f,
            c_raw,
            cmd_filter=self.cmd_filter,
            H=horizon,
            K=K,
            deterministic=True,
        )

    # ------------------------------------------------------------------ Step & reset lifecycle

    def _compute_vel_residual(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Instantaneous heading-frame linear and world-vertical yaw velocity residual wrt ``cmd_vel``."""
        rq = self.robot_root_quat_w
        rv_w = self.robot.data.body_link_lin_vel_w[:, self.robot_root_body_index]
        rw_w = self.robot.data.body_link_ang_vel_w[:, self.robot_root_body_index]
        v_h = quat_apply_inverse(yaw_quat(rq), rv_w)
        wz_w = rw_w[:, 2]
        target = self.cmd_vel
        ex = v_h[:, 0] - target[:, 0]
        ey = v_h[:, 1] - target[:, 1]
        ew = wz_w - target[:, 2]
        e_vec = torch.stack([ex, math.sqrt(1.5) * ey, 0.5 * ew], dim=-1)
        return e_vec, torch.hypot(ex, ey), ew.abs()

    def _log_segment_step(self, mask: torch.Tensor) -> None:
        ids = mask.nonzero().squeeze(-1)
        if ids.numel() == 0:
            return
        reward = getattr(self._env, "reward_buf", None)
        pos = self.seg_len[ids].clamp_max(self.max_ep_steps - 1)
        if reward is not None:
            self.seg_rewards[ids, pos] = reward[ids]
        e_vec, _, _ = self._compute_vel_residual()
        norm_sq = (e_vec[ids, 0] / 0.15) ** 2 + (e_vec[ids, 1] / 0.15) ** 2 + (e_vec[ids, 2] / 0.125) ** 2
        self.seg_sq_err[ids] += norm_sq
        self.seg_len[ids] = (self.seg_len[ids] + 1).clamp_max(self.max_ep_steps)

    def _finalize_segments(self, env_ids: torch.Tensor, fell_mask: torch.Tensor | None = None) -> None:
        if env_ids.numel() == 0:
            return
        lens = self.seg_len[env_ids]
        valid = lens >= 10
        if not bool(valid.any()):
            self.seg_len[env_ids] = 0
            self.seg_sq_err[env_ids] = 0.0
            return
        v_ids = env_ids[valid]
        v_lens = lens[valid]
        T = int(v_lens.max().item())
        r = self.seg_rewards[v_ids, :T].double()
        tmask = torch.arange(T, device=self.device)[None, :] < v_lens[:, None]
        disc = (r * tmask * self._gamma_pow[:T][None, :]).sum(dim=1)
        fell = fell_mask[valid] if fell_mask is not None else torch.zeros(v_ids.numel(), dtype=torch.bool, device=self.device)
        k_ach = torch.where(fell, torch.full_like(v_lens, self.max_ep_steps), v_lens)
        g_norm = (disc * self.cfg.g_max / achievable_return(k_ach, self.cfg.max_step_reward, self.cfg.gamma)).float()
        rmse = torch.sqrt(self.seg_sq_err[v_ids] / v_lens.float().clamp_min(1.0))

        self.sampler.update_stats(self.active_bin[v_ids], g_norm, vel_rmses=rmse, fell=fell)
        self.metrics["episode_return_to_go"][v_ids] = g_norm
        self.seg_len[env_ids] = 0
        self.seg_sq_err[env_ids] = 0.0

    def _write_state_to_sim(self, env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel):
        if self._locked:
            joint_pos, joint_vel = joint_pos[:, self._slots], joint_vel[:, self._slots]
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[env_ids] = True
        if self.seg_len.sum() > 0 and hasattr(self._env, "reward_buf"):
            self._log_segment_step(mask)
            terminated = (
                self._env.termination_manager.terminated[env_ids]
                if hasattr(self._env, "termination_manager")
                else torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
            )
            self._finalize_segments(env_ids, fell_mask=terminated)

        m = env_ids.numel()
        c_new, b_new, hold_new = self.sampler.sample(m, dt=self._env.step_dt)
        if self.forced_cmd_raw is not None:
            c_new = self.forced_cmd_raw[env_ids]
            b_new = self.sampler.bin_of_cmd(c_new)
            hold_new = torch.full_like(hold_new, 100_000)

        self.cmd_raw[env_ids] = c_new
        self.active_bin[env_ids] = b_new
        self.steps_until_resample[env_ids] = hold_new
        self.ema_vel_err[env_ids] = 0.0
        self.clip_end[env_ids] = False

        # Randomize initial gait phase on walking starts; 0 on stand starts.
        init_phi = 2.0 * math.pi * torch.rand(m, device=self.device)
        is_stand = b_new == STAND_BIN_INDEX
        init_phi = torch.where(is_stand, torch.zeros_like(init_phi), init_phi)
        # Half of resets start from standing ramp, half start already in steady gait at target velocity.
        warm_gait = (~is_stand) & (torch.rand(m, device=self.device) < 0.5)
        self.cmd_filter.reset(env_ids=env_ids, c_raw=c_new, init_to_target=False, phi=init_phi)
        if bool(warm_gait.any()):
            w_ids = env_ids[warm_gait]
            self.cmd_filter.v[w_ids] = c_new[warm_gait]

        # Build initial c_cmd & synthesizer state for reset envs.
        st_f = self.cmd_filter.get_state(env_ids)
        _, cc_init = self.cmd_filter.step_functional(st_f, c_new, step_phase=False)
        rand_yaw = sample_uniform(-math.pi, math.pi, (m,), device=self.device) if self.cfg.random_heading_reset else torch.zeros(m, device=self.device)
        self.synth.reset(env_ids=env_ids, c_cmd=cc_init, anchor_yaw=rand_yaw, deterministic=False)

        # Evaluate k=0 reference state for simulator spawn without advancing global envs.
        st_s = self.synth.get_state(env_ids)
        self._save_pre_state_sub(env_ids, st_f, st_s)
        _, r71_init, gk_init, gl_init = self.synth.step_functional(st_s, cc_init, deterministic=False)
        self._c_cmd[env_ids] = cc_init
        self._ref_71[env_ids] = r71_init
        self._g_kin[env_ids] = gk_init
        self._goal[env_ids] = gl_init
        b_init = self.synth.ref71_to_bodies(r71_init)
        for k in self._bodies:
            self._bodies[k][env_ids] = b_init[k]

        root_pos = r71_init[:, 0:3] + self._env.scene.env_origins[env_ids]
        root_pos[:, 2] += self.cfg.reset_z_offset  # +9 mm clearance over micro-roughness heightfield
        root_ori = r71_init[:, 3:7].clone()
        root_lin_vel = r71_init[:, 36:39].clone()
        root_ang_vel = r71_init[:, 39:42].clone()
        joint_pos = r71_init[:, 7:36].clone()
        joint_vel = r71_init[:, 42:71].clone()

        keys = ["x", "y", "z", "roll", "pitch", "yaw"]
        if self.cfg.pose_range:
            ranges = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
            rs = sample_uniform(ranges[:, 0], ranges[:, 1], (m, 6), device=self.device)
            root_pos = root_pos + rs[:, 0:3]
            root_ori = quat_mul(quat_from_euler_xyz(rs[:, 3], rs[:, 4], rs[:, 5]), root_ori)
        if self.cfg.velocity_range:
            ranges = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
            rs = sample_uniform(ranges[:, 0], ranges[:, 1], (m, 6), device=self.device)
            root_lin_vel = root_lin_vel + rs[:, 0:3]
            root_ang_vel = root_ang_vel + rs[:, 3:6]
        lo, hi = self.cfg.joint_position_range
        if hi > lo:
            joint_pos = joint_pos + sample_uniform(lo, hi, joint_pos.shape, device=self.device)

        self._write_state_to_sim(env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel)
        self.update_relative_body_poses()

    def update_relative_body_poses(self) -> None:
        nb = len(self.cfg.body_names)
        anchor_pos = self.anchor_pos_w[:, None, :].repeat(1, nb, 1)
        anchor_quat = self.anchor_quat_w[:, None, :].repeat(1, nb, 1)
        robot_anchor_pos = self.robot_anchor_pos_w[:, None, :].repeat(1, nb, 1)
        robot_anchor_quat = self.robot_anchor_quat_w[:, None, :].repeat(1, nb, 1)
        delta_pos_w = robot_anchor_pos
        delta_pos_w[..., 2] = anchor_pos[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat, quat_inv(anchor_quat)))
        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            reset_buf = getattr(self._env, "reset_buf", None)
            active_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if reset_buf is None else ~reset_buf

            # 1. Update causal EMA velocity residual on active envs from the realized simulator step.
            e_vec, _, _ = self._compute_vel_residual()
            if bool(active_mask.any()):
                self.ema_vel_err[active_mask] = (1.0 - self.cfg.ema_vel_alpha) * self.ema_vel_err[active_mask] + self.cfg.ema_vel_alpha * e_vec[active_mask]
                self._log_segment_step(active_mask)

            # 2. Mid-episode command resampling when hold timer expires.
            self.steps_until_resample -= 1
            due = active_mask & (self.steps_until_resample <= 0) & (self.forced_cmd_raw is None)
            if bool(due.any()):
                due_ids = due.nonzero().squeeze(-1)
                self._finalize_segments(due_ids, fell_mask=None)
                c_new, b_new, hold_new = self.sampler.sample(due_ids.numel(), prev_cmd_raw=self.cmd_raw[due_ids], dt=self._env.step_dt)
                self.cmd_raw[due_ids] = c_new
                self.active_bin[due_ids] = b_new
                self.steps_until_resample[due_ids] = hold_new

            # 3. Advance command filter & velocity motion synthesizer across all envs (saving pre-step state for imagination).
            self._pre_filter_state = self.cmd_filter.get_state()
            self._pre_synth_state = self.synth.get_state()
            self._c_cmd = self.cmd_filter.step(self.cmd_raw, step_phase=True)
            self._ref_71, self._g_kin, self._goal = self.synth.step(self._c_cmd, deterministic=False)
            self._bodies = self.synth.ref71_to_bodies(self._ref_71)
        else:
            st_f = self.cmd_filter.get_state(env_ids)
            st_s = self.synth.get_state(env_ids)
            self._save_pre_state_sub(env_ids, st_f, st_s)
            nxt_f, cc = self.cmd_filter.step_functional(st_f, self.cmd_raw[env_ids], step_phase=True)
            self.cmd_filter.set_state(nxt_f, env_ids)
            nxt_s, r71, gk, gl = self.synth.step_functional(st_s, cc, deterministic=False)
            self.synth.set_state(nxt_s, env_ids)
            self._c_cmd[env_ids] = cc
            self._ref_71[env_ids] = r71
            self._g_kin[env_ids] = gk
            self._goal[env_ids] = gl
            b_sub = self.synth.ref71_to_bodies(r71)
            for k in self._bodies:
                self._bodies[k][env_ids] = b_sub[k]

        self.update_relative_body_poses()

    def _update_metrics(self) -> None:
        _, err_xy, err_wz = self._compute_vel_residual()
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(-1)
        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)
        self.metrics["error_lin_vel_xy"] = err_xy
        self.metrics["error_ang_vel_z"] = err_wz
        self.metrics["curriculum_stage"][:] = float(self.sampler.stage)

    _ghost_model = None

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return
        if self._ghost_model is None:
            import copy

            m = copy.deepcopy(self._env.sim.mj_model)
            for gi in range(m.ngeom):
                if m.geom_contype[gi] != 0 or m.geom_conaffinity[gi] != 0:
                    m.geom_rgba[gi, 3] = 0
                else:
                    m.geom_rgba[gi] = (0.2, 0.8, 0.4, 0.45)
            self._ghost_model = m
        indexing = self.robot.indexing
        free_q = indexing.free_joint_q_adr.cpu().numpy()
        joint_q = indexing.joint_q_adr.cpu().numpy()
        root_pos = self.root_pos_w.cpu().numpy()
        root_quat = self.root_quat_w.cpu().numpy()
        joint_pos = (self.joint_pos[:, self._slots] if self._locked else self.joint_pos).cpu().numpy()
        for e in env_indices:
            qpos = np.zeros(self._ghost_model.nq)
            qpos[free_q[0:3]] = root_pos[e]
            qpos[free_q[3:7]] = root_quat[e]
            qpos[joint_q] = joint_pos[e]
            visualizer.add_ghost_mesh(qpos, model=self._ghost_model, label=f"omni_ghost_{e}")


@dataclass(kw_only=True)
class OmniVelocityMotionCommandCfg(CommandTermCfg):
    npz_files: list[str]
    anchor_body_name: str = "torso_link"
    root_body_name: str = "pelvis"
    body_names: tuple[str, ...]
    entity_name: str = "robot"
    future_frames: int = FUTURE_FRAMES_DEFAULT
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (0.0, 0.0)
    reset_z_offset: float = 0.009  # +9 mm clearance over micro-roughness heightfield
    random_heading_reset: bool = True
    ema_vel_alpha: float = 0.08
    initial_curriculum_stage: int = 1
    gamma: float = 0.99
    g_max: float = 10.0
    max_step_reward: float = 0.1
    max_logged_steps: int = 1024
    compact_library: bool = True
    library_fp16: bool = True
    locked_joint_ids: tuple[int, ...] = ()
    feasible_refs: bool = False
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> OmniVelocityMotionCommand:
        return OmniVelocityMotionCommand(self, env)
