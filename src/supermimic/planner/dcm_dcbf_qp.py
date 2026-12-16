"""<2 ms 4-Step DCM-Footstep Convex QP with Discrete-Time CBFs & Hierarchical Planner.

Pure NumPy / SciPy implementation (zero external C++ QP dependencies, zero PyTorch):
  1. Exact linear fixed-``T_k`` 3D-LIPM DCM recursion:
       ``xi_k = p_k + exp(omega_0 * T_k) * (xi_{k-1} - p_k)``  (k = 1..4)
     with terminal double-support capture ``xi_N in Conv(p_{N-1}, p_N)``;
  2. Strict G1 kinematic reachability & anti-crossover linear half-spaces;
  3. Linearized Discrete-Time Control Barrier Function (DCBF) moving-obstacle constraints:
       ``h_{k+1}(p_{k+1}) >= (1 - gamma) * h_k(p_k)``  and  ``h_k(p_k) >= 0``;
  4. Sub-millisecond Goldfarb-Idnani dual active-set convex QP solver (with ``scipy`` SLSQP
     backup) + Emergency 2-Step Capture-Stop fallback (``u_1 = free_space_proj(xi_0)``,
     ``u_2 = DS-stop``) whenever the QP is infeasible;
  5. ``HierarchicalFootstepPlanner`` combining ``HybridGoalAnchor`` + ``SpatiotemporalFootstepAStar``
     + ``DCMFootstepQP`` + ``MidSwingTargetLock`` -> canonical 17-D ``g_step``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Self

import numpy as np

from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.spatiotemporal_astar import (
    SpatiotemporalFootstepAStar,
    check_step_kinematics,
)
from supermimic.planner.terminal_stance import (
    AnchorState,
    HybridGoalAnchor,
    ManipulationTerminalStance,
    compute_manipulation_terminal_stance,
    dual_foot_zmp_margin,
)
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_FOOT_COLLISION_RADIUS,
    G1_LOW_OBS_HEIGHT_MAX,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_UPPER_BODY_RADIUS,
    G1_V_SWING_MAX,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DynamicObstacleTube,
    FootstepPlan,
    FootstepTarget,
    MidSwingTargetLock,
    local_to_world_pose_np,
    parse_foot,
    parse_mode,
    rot2d_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

# ---------------------------------------------------------------------------
# Sub-Millisecond Pure-NumPy Strictly Convex QP Solver (Goldfarb-Idnani + SLSQP)
# ---------------------------------------------------------------------------


def solve_convex_qp_np(
    H: np.ndarray,
    g: np.ndarray,
    A_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    C_eq: np.ndarray | None = None,
    d_eq: np.ndarray | None = None,
    *,
    tol: float = 1e-7,
    max_iter: int = 80,
) -> tuple[np.ndarray, bool]:
    """Solve ``min_z 0.5 * z^T H z + g^T z`` s.t. ``C_eq z = d_eq``, ``A_ineq z <= b_ineq``.

    Uses nullspace equality elimination + Goldfarb-Idnani dual active-set (~0.05-0.25 ms
    for 8 variables), with ``scipy.optimize.minimize(method='SLSQP')`` fallback for
    degenerate constraint cones.
    """
    n = H.shape[0]
    H_sym = 0.5 * (H + H.T) + 1e-9 * np.eye(n, dtype=np.float64)

    # 1. Eliminate linear equalities z = z_p + Z w
    if C_eq is not None and C_eq.size > 0:
        C = np.asarray(C_eq, dtype=np.float64)
        d = np.asarray(d_eq, dtype=np.float64).reshape(-1)
        u_svd, s_svd, vt_svd = np.linalg.svd(C, full_matrices=True)
        rank = int(np.sum(s_svd > 1e-9))
        if rank == 0:
            z_p = np.zeros(n, dtype=np.float64)
            Z = np.eye(n, dtype=np.float64)
        else:
            # Minimum-norm particular solution
            c_pinv_d = (vt_svd[:rank].T * (1.0 / s_svd[:rank])) @ (u_svd[:, :rank].T @ d)
            if np.max(np.abs(C @ c_pinv_d - d)) > 1e-5:
                return np.zeros(n, dtype=np.float64), False
            z_p = c_pinv_d
            Z = vt_svd[rank:].T
        if Z.shape[1] == 0:
            if A_ineq is not None and A_ineq.size > 0:
                ok = bool(np.all(A_ineq @ z_p <= b_ineq + 1e-5))
                return z_p, ok
            return z_p, True
        H_r = Z.T @ H_sym @ Z
        g_r = Z.T @ (H_sym @ z_p + g)
        if A_ineq is not None and A_ineq.size > 0:
            A_r = A_ineq @ Z
            b_r = b_ineq - A_ineq @ z_p
        else:
            A_r = np.zeros((0, Z.shape[1]), dtype=np.float64)
            b_r = np.zeros(0, dtype=np.float64)
    else:
        z_p = np.zeros(n, dtype=np.float64)
        Z = np.eye(n, dtype=np.float64)
        H_r = H_sym
        g_r = g.copy()
        A_r = np.zeros((0, n), dtype=np.float64) if A_ineq is None else np.asarray(A_ineq, dtype=np.float64)
        b_r = np.zeros(0, dtype=np.float64) if b_ineq is None else np.asarray(b_ineq, dtype=np.float64).reshape(-1)

    r_dim = H_r.shape[0]
    m_ineq = A_r.shape[0]

    # Normalize zero/degenerate inequality rows
    if m_ineq > 0:
        row_norms = np.linalg.norm(A_r, axis=1)
        zero_rows = row_norms <= 1e-11
        if np.any(zero_rows):
            if np.any(b_r[zero_rows] < -1e-6):
                return z_p, False
            keep = ~zero_rows
            A_r = A_r[keep]
            b_r = b_r[keep]
            row_norms = row_norms[keep]
            m_ineq = A_r.shape[0]
        if m_ineq > 0:
            A_r = A_r / row_norms[:, None]
            b_r = b_r / row_norms

    try:
        H_inv = np.linalg.inv(H_r)
    except np.linalg.LinAlgError:
        return z_p, False
    w = -(H_inv @ g_r)

    if m_ineq == 0:
        return z_p + Z @ w, True

    active: list[int] = []
    u_mult: list[float] = []
    gi_failed = False

    for _ in range(max_iter):
        slacks = b_r - A_r @ w
        for idx_a in active:
            slacks[idx_a] = 0.0
        q = int(np.argmin(slacks))
        if slacks[q] >= -tol:
            return z_p + Z @ w, True

        n_plus = A_r[q]
        u_plus = 0.0

        inner_guard = 0
        while inner_guard < max_iter:
            inner_guard += 1
            k_act = len(active)
            h_inv_np = H_inv @ n_plus
            if k_act == 0:
                dw = -h_inv_np
                du = None
            else:
                N_act_T = A_r[active]  # (k_act, r_dim)
                HN = H_inv @ N_act_T.T  # (r_dim, k_act)
                S = N_act_T @ HN  # (k_act, k_act) Schur complement
                rhs_s = -(N_act_T @ h_inv_np)
                if k_act == 1:
                    s00 = float(S[0, 0])
                    if abs(s00) <= 1e-18:
                        gi_failed = True
                        break
                    du_0 = float(rhs_s[0]) / s00
                    du = np.array([du_0], dtype=np.float64)
                    dw = -h_inv_np - HN[:, 0] * du_0
                elif k_act == 2:
                    s00 = float(S[0, 0]); s01 = float(S[0, 1]); s11 = float(S[1, 1])
                    det = s00 * s11 - s01 * s01
                    if abs(det) <= 1e-18:
                        gi_failed = True
                        break
                    inv_d = 1.0 / det
                    r0 = float(rhs_s[0]); r1 = float(rhs_s[1])
                    du0 = (s11 * r0 - s01 * r1) * inv_d
                    du1 = (-s01 * r0 + s00 * r1) * inv_d
                    du = np.array([du0, du1], dtype=np.float64)
                    dw = -h_inv_np - (HN[:, 0] * du0 + HN[:, 1] * du1)
                else:
                    try:
                        du = np.linalg.solve(S, rhs_s)
                    except np.linalg.LinAlgError:
                        gi_failed = True
                        break
                    dw = -h_inv_np - HN @ du

            dw_norm_sq = float(dw @ dw)
            # Dual blocking step length
            t1 = float("inf")
            drop_pos = -1
            if du is not None:
                for j in range(k_act):
                    du_j = float(du[j])
                    if du_j < -1e-12:
                        cand_t = -u_mult[j] / du_j
                        if cand_t < t1:
                            t1 = cand_t
                            drop_pos = j

            if dw_norm_sq <= 1e-22:
                if drop_pos < 0 or not math.isfinite(t1):
                    return z_p, False
                assert du is not None
                for j in range(k_act):
                    u_mult[j] += t1 * float(du[j])
                u_plus += t1
                active.pop(drop_pos)
                u_mult.pop(drop_pos)
                continue

            denom = float(n_plus @ dw)
            if denom >= -1e-13:
                gi_failed = True
                break
            t2 = (float(b_r[q]) - float(n_plus @ w)) / denom
            t_step = min(t2, t1)
            if not math.isfinite(t_step) or t_step < -1e-9:
                gi_failed = True
                break
            t_step = max(t_step, 0.0)

            w = w + t_step * dw
            if du is not None:
                for j in range(k_act):
                    u_mult[j] += t_step * float(du[j])
            u_plus += t_step

            if t2 <= t1 + 1e-12:
                active.append(q)
                u_mult.append(u_plus)
                break
            else:
                active.pop(drop_pos)
                u_mult.pop(drop_pos)

        if gi_failed:
            break
    else:
        gi_failed = True

    # Fallback / infeasibility confirmation via SciPy SLSQP on reduced space
    def _obj(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        hx = H_r @ x_vec
        return 0.5 * float(np.dot(x_vec, hx)) + float(np.dot(g_r, x_vec)), hx + g_r

    cons = [{"type": "ineq", "fun": lambda x_vec: b_r - A_r @ x_vec, "jac": lambda _: -A_r}]
    from scipy.optimize import minimize

    res = minimize(_obj, np.zeros(r_dim, dtype=np.float64), method="SLSQP", jac=True, constraints=cons, options={"maxiter": 60, "ftol": 1e-8})
    w_cand = np.asarray(res.x, dtype=np.float64)
    if np.all(np.isfinite(w_cand)) and np.all(A_r @ w_cand <= b_r + 1e-4):
        return z_p + Z @ w_cand, True
    return z_p, False


# ---------------------------------------------------------------------------
# Emergency 2-Step Capture-Stop Fallback (u_1 = free_space_proj(xi_0), u_2 = DS-stop)
# ---------------------------------------------------------------------------


def compute_capture_stop_fallback(
    stance_foot: int | str,
    p_stance: np.ndarray,
    psi_stance: float,
    xi_0: np.ndarray,
    *,
    obstacles: list[DynamicObstacleTube] | None = None,
    t_now: float = 0.0,
    phi: float = 0.0,
    locked_step1: FootstepTarget | None = None,
    v_swing_max: float = G1_V_SWING_MAX,
    p_swing_cur: np.ndarray | None = None,
    omega_0: float = G1_OMEGA_0,
    t1_duration: float | None = None,
) -> tuple[list[FootstepTarget], np.ndarray]:
    """Compute collision-free 2-step emergency capture-stop given touchdown DCM ``xi_td1`` (``xi_0``)."""
    f0 = parse_foot(stance_foot)
    ps = np.asarray(p_stance, dtype=np.float64)
    ground_z = float(ps[2]) if ps.size >= 3 else 0.0
    psis = float(wrap_to_pi_np(psi_stance))
    xi = np.asarray(xi_0, dtype=np.float64)[:2].copy()
    obs_list = obstacles or []

    f1 = 1 - f0
    t1_dur = 0.32 if t1_duration is None else float(np.clip(t1_duration, 0.30, 0.55))

    if locked_step1 is not None and phi > 0.65:
        p1_xy = locked_step1.xy.copy()
        psi1 = locked_step1.yaw
        t1_dur = locked_step1.step_duration
    else:
        p1_xy = xi.copy()
        psi1 = psis
        # Alternating projection onto kinematic reach/anti-crossover and obstacle free-space
        for _ in range(4):
            # 1. Push out of moving obstacles at t_now + t1_dur
            t_td1 = t_now + (1.0 - float(np.clip(phi, 0.0, 1.0))) * t1_dur
            for obs in obs_list:
                c = obs.center_at(t_td1)
                r_safe = obs.radius_at(t_td1) + max(
                    G1_FOOT_COLLISION_RADIUS,
                    0.20 if obs.height > G1_LOW_OBS_HEIGHT_MAX else 0.12,
                )
                diff = p1_xy - c
                dist = float(math.hypot(float(diff[0]), float(diff[1])))
                if dist < r_safe:
                    if dist > 1e-6:
                        p1_xy = c + (r_safe / dist) * diff
                    else:
                        lat_dir = 1.0 if f1 == FOOT_LEFT else -1.0
                        p1_xy = c + r_safe * np.array([-math.sin(psis) * lat_dir, math.cos(psis) * lat_dir])

            # 2. Clamp into training-aligned G1 kinematic reach & strict anti-crossover wrt stance foot
            dp1, _ = world_to_local_pose_np(np.array([p1_xy[0], p1_xy[1], 0.0]), psi1, ps, psis)
            dx1 = float(np.clip(dp1[0], -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
            if f1 == FOOT_LEFT:
                dy1 = float(np.clip(dp1[1], G1_MIN_LATERAL_Y + 0.002, G1_MAX_LATERAL_Y))
            else:
                dy1 = float(np.clip(dp1[1], -G1_MAX_LATERAL_Y, -(G1_MIN_LATERAL_Y + 0.002)))
            p1_w, _ = local_to_world_pose_np(np.array([dx1, dy1, 0.0]), 0.0, ps, psis)
            p1_xy = p1_w[:2].copy()

            # 3. Respect shrinking mid-swing box if 0 < phi <= 0.65
            if 0.0 < phi <= 0.65 and p_swing_cur is not None:
                sw_xy = np.asarray(p_swing_cur, dtype=np.float64)[:2]
                r_sw = v_swing_max * (1.0 - phi) * t1_dur
                d_sw = p1_xy - sw_xy
                n_sw = float(math.hypot(float(d_sw[0]), float(d_sw[1])))
                if n_sw > r_sw and n_sw > 1e-9:
                    p1_xy = sw_xy + (r_sw / n_sw) * d_sw

    ds1 = 0.05
    t2_dur = 0.36
    # Propagate from p_1 touchdown (xi_td1 = xi) around p_1 over T_2 + T_DS_1 to p_2 touchdown.
    b1 = math.exp(omega_0 * (t2_dur + ds1))
    xi_td2 = p1_xy + b1 * (xi - p1_xy)

    # Step 2 (DS-stop companion foot beside p1, or capturing xi_td2 if step 1 was frozen)
    f2 = f0
    lat2 = G1_NOMINAL_STANCE_WIDTH if f2 == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
    if locked_step1 is not None and phi > 0.65:
        p2_cand_xy = xi_td2.copy()
    else:
        p2_w_nom, _ = local_to_world_pose_np(
            np.array([0.0, lat2, 0.0]),
            0.0,
            np.array([p1_xy[0], p1_xy[1], ground_z]),
            psi1,
        )
        p2_cand_xy = p2_w_nom[:2].copy()

    t_td2 = t_now + (1.0 - float(np.clip(phi, 0.0, 1.0))) * t1_dur + ds1 + t2_dur
    for _ in range(3):
        for obs in obs_list:
            c2 = obs.center_at(t_td2)
            r2 = obs.radius_at(t_td2) + G1_FOOT_COLLISION_RADIUS + 0.02
            diff2 = p2_cand_xy - c2
            dist2 = float(math.hypot(float(diff2[0]), float(diff2[1])))
            if dist2 < r2:
                if dist2 > 1e-6:
                    p2_cand_xy = c2 + (r2 / dist2) * diff2
                else:
                    sgn = 1.0 if f2 == FOOT_LEFT else -1.0
                    p2_cand_xy = c2 + r2 * np.array([-math.sin(psi1) * sgn, math.cos(psi1) * sgn])
        dp2, _ = world_to_local_pose_np(
            np.array([p2_cand_xy[0], p2_cand_xy[1], 0.0]),
            psi1,
            np.array([p1_xy[0], p1_xy[1], 0.0]),
            psi1,
        )
        dx2 = float(np.clip(dp2[0], -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
        if f2 == FOOT_LEFT:
            dy2 = float(np.clip(dp2[1], G1_MIN_LATERAL_Y + 0.002, G1_MAX_LATERAL_Y))
        else:
            dy2 = float(np.clip(dp2[1], -G1_MAX_LATERAL_Y, -(G1_MIN_LATERAL_Y + 0.002)))
        p2_w, _ = local_to_world_pose_np(
            np.array([dx2, dy2, 0.0]),
            0.0,
            np.array([p1_xy[0], p1_xy[1], ground_z]),
            psi1,
        )
        p2_cand_xy = p2_w[:2].copy()

    t_cur = float(t_now)
    dt_rem_1 = max(0.02, (1.0 - float(np.clip(phi, 0.0, 1.0))) * t1_dur)
    step1 = FootstepTarget(
        foot=f1,
        pos=np.array([p1_xy[0], p1_xy[1], ground_z], dtype=np.float64),
        yaw=psi1,
        step_duration=t1_dur,
        ds_duration=ds1,
        is_stop=False,
        t_start=t_cur,
        t_end=t_cur + dt_rem_1 + ds1,
    )
    step2 = FootstepTarget(
        foot=f2,
        pos=np.array([p2_cand_xy[0], p2_cand_xy[1], ground_z], dtype=np.float64),
        yaw=psi1,
        step_duration=t2_dur,
        ds_duration=0.40,
        is_stop=True,
        t_start=step1.t_end,
        t_end=step1.t_end + t2_dur + 0.40,
    )
    xi_traj = np.vstack([xi, xi_td2])
    return [step1, step2], xi_traj


# ---------------------------------------------------------------------------
# 20-50 Hz 4-Step DCM-Footstep Convex QP with Linearized Discrete-Time CBFs
# ---------------------------------------------------------------------------


@dataclass
class DCMQPResult:
    """Solution of the 4-Step DCM-Footstep Convex QP."""

    steps: list[FootstepTarget]
    xi_traj: np.ndarray  # (N, 2) exact touchdown DCMs [xi_td1, ..., xi_tdN]
    feasible: bool
    used_capture_stop: bool
    solve_time_ms: float


class DCMFootstepQP:
    """<2 ms 4-Step DCM-Footstep Convex QP with Discrete-Time CBF obstacle constraints."""

    def __init__(
        self,
        *,
        n_steps: int = 4,
        omega_0: float = G1_OMEGA_0,
        cbf_gamma: float = 0.80,
        w_ref: float = 12.0,
        w_terminal: float = 45.0,
        w_rel_step: float = 4.0,
        w_dcm_step: float = 3.5,
        w_terminal_capture: float = 80.0,
        sqp_passes: int = 2,
    ) -> None:
        self.n_steps = int(max(2, n_steps))
        self.omega_0 = float(omega_0)
        self.cbf_gamma = float(np.clip(cbf_gamma, 0.05, 0.95))
        self.w_ref = float(w_ref)
        self.w_terminal = float(w_terminal)
        self.w_rel_step = float(w_rel_step)
        self.w_dcm_step = float(w_dcm_step)
        self.w_terminal_capture = float(w_terminal_capture)
        self.sqp_passes = int(max(1, sqp_passes))
        self._last_H: np.ndarray | None = None

        # Inscribed 8-gon normals for linear L2 disk approximation ||dp||_2 <= r_max
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        self._oct_normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    @property
    def last_hessian_cond(self) -> float:
        """Condition number ``cond(H)`` of the most recently assembled QP Hessian (computed lazily)."""
        if self._last_H is None:
            return 1.0
        n = self._last_H.shape[0]
        return float(np.linalg.cond(0.5 * (self._last_H + self._last_H.T) + 1e-9 * np.eye(n)))

    def compute_dcm_trajectory(
        self,
        xi_td1: np.ndarray,
        p_steps_xy: np.ndarray,
        durations: np.ndarray,
        ds_durations: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate exact touchdown DCM recursion for ``k = 1..N-1``:

        ``xi_td[k] = p[k-1] + exp(omega_0 * (T[k] + T_DS[k-1])) * (xi_td[k-1] - p[k-1])``
        (with 0-based arrays, ``traj[0] = xi_td1`` at ``p_1`` touchdown and ``traj[N-1] = xi_tdN``
        at ``p_N`` touchdown — no extra divergence past ``p_N``).
        """
        n = p_steps_xy.shape[0]
        traj = np.zeros((n, 2), dtype=np.float64)
        if n == 0:
            return traj
        traj[0] = np.asarray(xi_td1, dtype=np.float64)[:2]
        for k in range(n - 1):
            ds_k = 0.0 if ds_durations is None else max(0.0, float(ds_durations[k]))
            dt_k = float(durations[k + 1]) + ds_k
            b_k = math.exp(self.omega_0 * dt_k)
            pk = p_steps_xy[k]
            traj[k + 1] = pk + b_k * (traj[k] - pk)
        return traj

    def _build_dcm_matrices(
        self,
        xi_td1: np.ndarray,
        durations: np.ndarray,
        ds_durations: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
        """Build backward-normalized exact affine maps ``s_m * xi_td_{m+1}(z) = M_norm[m] @ z + d_norm[m]``.

        Here ``s_0 = 1.0`` and ``s_m = exp(-omega_0 * sum_{j=0}^{m-1} (T_{j+1} + T_DS_j)) <= 1.0``,
        so every coefficient in ``M_norm[m]`` satisfies ``|entry| <= 1.0`` (eliminating ``exp(omega * sum T)``
        Hessian ill-conditioning).
        """
        n = len(durations)
        dim = 2 * n
        xi1 = np.asarray(xi_td1, dtype=np.float64)[:2].copy()
        s_list: list[float] = [1.0]
        for k in range(n - 1):
            ds_k = 0.0 if ds_durations is None else max(0.0, float(ds_durations[k]))
            dt_k = float(durations[k + 1]) + ds_k
            s_list.append(s_list[-1] * math.exp(-self.omega_0 * dt_k))

        M_list: list[np.ndarray] = [np.zeros((2, dim), dtype=np.float64)]
        d_list: list[np.ndarray] = [xi1.copy()]
        for m in range(1, n):
            w_prev = s_list[m - 1] - s_list[m]  # strictly in (0, 1)
            M_m = M_list[m - 1].copy()
            M_m[0, 2 * (m - 1)] -= w_prev
            M_m[1, 2 * (m - 1) + 1] -= w_prev
            M_list.append(M_m)
            d_list.append(xi1.copy())
        return M_list, d_list, s_list

    def _assemble_and_solve_pass(
        self,
        p0_xy: np.ndarray,
        psi0: float,
        foot0: int,
        xi_0: np.ndarray,
        ref_xy: np.ndarray,
        lin_xy: np.ndarray,
        yaws: np.ndarray,
        feet: list[int],
        durations: np.ndarray,
        ds_durations: np.ndarray,
        t_landings: np.ndarray,
        obstacles: list[DynamicObstacleTube],
        *,
        phi: float,
        locked_p1_xy: np.ndarray | None,
        v_swing_max: float,
        p_swing_xy: np.ndarray | None,
        exact_midpoint_capture: bool,
        prev_xy: np.ndarray | None = None,
        prev_w: np.ndarray | None = None,
        esdf: DualESDF | None = None,
    ) -> tuple[np.ndarray, bool]:
        n = len(feet)
        dim = 2 * n
        has_lock_eq = locked_p1_xy is not None and phi > 0.65
        M_norm, d_norm, s_list = self._build_dcm_matrices(xi_0, durations, ds_durations)

        H = np.zeros((dim, dim), dtype=np.float64)
        g = np.zeros(dim, dtype=np.float64)

        # 1. Reference foothold tracking + temporal prev-plan smoothing + relative step smoothness + DCM centering
        for k in range(n):
            i0 = 2 * k
            w_r = self.w_terminal if k >= n - 2 else self.w_ref
            H[i0, i0] += w_r
            H[i0 + 1, i0 + 1] += w_r
            g[i0] -= w_r * ref_xy[k, 0]
            g[i0 + 1] -= w_r * ref_xy[k, 1]

            # Temporal smoothing toward shifted previous committed plan: 0.5 * w_prev_k * ||p_k - p_prev_k||_2^2
            if prev_xy is not None and prev_w is not None and k < prev_xy.shape[0] and not (k == 0 and has_lock_eq):
                w_pk = float(prev_w[k])
                if w_pk > 0.0:
                    H[i0, i0] += w_pk
                    H[i0 + 1, i0 + 1] += w_pk
                    g[i0] -= w_pk * float(prev_xy[k, 0])
                    g[i0 + 1] -= w_pk * float(prev_xy[k, 1])

            # Step displacement regularization (p_k - p_{k-1}) ~ (ref_k - ref_{k-1})
            w_rs = self.w_rel_step
            if k == 0:
                H[0, 0] += w_rs
                H[1, 1] += w_rs
                g[0] -= w_rs * ref_xy[0, 0]
                g[1] -= w_rs * ref_xy[0, 1]
            else:
                ip = 2 * (k - 1)
                H[i0, i0] += w_rs
                H[i0 + 1, i0 + 1] += w_rs
                H[ip, ip] += w_rs
                H[ip + 1, ip + 1] += w_rs
                H[i0, ip] -= w_rs
                H[ip, i0] -= w_rs
                H[i0 + 1, ip + 1] -= w_rs
                H[ip + 1, i0 + 1] -= w_rs
                dx_r = ref_xy[k, 0] - ref_xy[k - 1, 0]
                dy_r = ref_xy[k, 1] - ref_xy[k - 1, 1]
                g[i0] -= w_rs * dx_r
                g[i0 + 1] -= w_rs * dy_r
                g[ip] += w_rs * dx_r
                g[ip + 1] += w_rs * dy_r

            # Backward-normalized intermediate DCM proximity ||s_k * (xi_td_{k+1} - p_{k+1})||^2 for k = 0..n-2
            if k < n - 1:
                J_dcm = M_norm[k].copy()
                sk = s_list[k]
                J_dcm[0, i0] -= sk
                J_dcm[1, i0 + 1] -= sk
                H += self.w_dcm_step * (J_dcm.T @ J_dcm)
                g += self.w_dcm_step * (J_dcm.T @ d_norm[k])

        # Backward-normalized terminal capture centering ||s_{N-1} * (xi_td_N - 0.5*(p_{N-1} + p_N))||^2
        s_end = s_list[n - 1]
        J_cap = M_norm[n - 1].copy()
        J_cap[0, 2 * (n - 2)] -= 0.5 * s_end
        J_cap[1, 2 * (n - 2) + 1] -= 0.5 * s_end
        J_cap[0, 2 * (n - 1)] -= 0.5 * s_end
        J_cap[1, 2 * (n - 1) + 1] -= 0.5 * s_end
        H += self.w_terminal_capture * (J_cap.T @ J_cap)
        g += self.w_terminal_capture * (J_cap.T @ d_norm[n - 1])
        self._last_H = H

        # 2. Linear Equality Constraints C z = d (preallocated, no vstack)
        n_eq = (2 if has_lock_eq else 0) + (2 if exact_midpoint_capture else 0)
        if n_eq > 0:
            C_mat: np.ndarray | None = np.zeros((n_eq, dim), dtype=np.float64)
            d_vec: np.ndarray | None = np.empty(n_eq, dtype=np.float64)
            eq_r = 0
            if has_lock_eq:
                assert locked_p1_xy is not None
                C_mat[eq_r, 0] = 1.0; d_vec[eq_r] = float(locked_p1_xy[0]); eq_r += 1
                C_mat[eq_r, 1] = 1.0; d_vec[eq_r] = float(locked_p1_xy[1]); eq_r += 1
            if exact_midpoint_capture:
                C_mat[eq_r] = J_cap[0]; d_vec[eq_r] = -float(d_norm[n - 1][0]); eq_r += 1
                C_mat[eq_r] = J_cap[1]; d_vec[eq_r] = -float(d_norm[n - 1][1]); eq_r += 1
        else:
            C_mat = None
            d_vec = None

        # 3. Linear Inequality Constraints A z <= b (single preallocated buffer)
        max_rows = 5 * n + 12 + 4 * n * len(obstacles)
        max_rows += 2 * n if esdf is not None else 0
        A_buf = np.zeros((max_rows, dim), dtype=np.float64)
        b_buf = np.empty(max_rows, dtype=np.float64)
        ar = 0

        # 3a. Training-aligned kinematic reachability & strict anti-crossover for every step k = 0..n-1
        y_min = G1_MIN_LATERAL_Y + 0.001
        y_max = G1_MAX_LATERAL_Y
        p0x, p0y = float(p0_xy[0]), float(p0_xy[1])
        for k in range(n):
            if k == 0 and has_lock_eq:
                continue
            psi_prev = psi0 if k == 0 else float(yaws[k - 1])
            cp = math.cos(psi_prev)
            sp = math.sin(psi_prev)
            ik = 2 * k
            if k == 0:
                off0 = cp * p0x + sp * p0y
                off1 = -sp * p0x + cp * p0y
                A_buf[ar, 0] = cp; A_buf[ar, 1] = sp; b_buf[ar] = G1_MAX_DX_FWD + off0; ar += 1
                A_buf[ar, 0] = -cp; A_buf[ar, 1] = -sp; b_buf[ar] = G1_MAX_DX_BWD - off0; ar += 1
                if feet[k] == FOOT_LEFT:
                    A_buf[ar, 0] = -sp; A_buf[ar, 1] = cp; b_buf[ar] = y_max + off1; ar += 1
                    A_buf[ar, 0] = sp; A_buf[ar, 1] = -cp; b_buf[ar] = -y_min - off1; ar += 1
                else:
                    A_buf[ar, 0] = -sp; A_buf[ar, 1] = cp; b_buf[ar] = -y_min + off1; ar += 1
                    A_buf[ar, 0] = sp; A_buf[ar, 1] = -cp; b_buf[ar] = y_max - off1; ar += 1
            else:
                ip = ik - 2
                A_buf[ar, ik] = cp; A_buf[ar, ik + 1] = sp; A_buf[ar, ip] = -cp; A_buf[ar, ip + 1] = -sp
                b_buf[ar] = G1_MAX_DX_FWD; ar += 1
                A_buf[ar, ik] = -cp; A_buf[ar, ik + 1] = -sp; A_buf[ar, ip] = cp; A_buf[ar, ip + 1] = sp
                b_buf[ar] = G1_MAX_DX_BWD; ar += 1
                if feet[k] == FOOT_LEFT:
                    A_buf[ar, ik] = -sp; A_buf[ar, ik + 1] = cp; A_buf[ar, ip] = sp; A_buf[ar, ip + 1] = -cp
                    b_buf[ar] = y_max; ar += 1
                    A_buf[ar, ik] = sp; A_buf[ar, ik + 1] = -cp; A_buf[ar, ip] = -sp; A_buf[ar, ip + 1] = cp
                    b_buf[ar] = -y_min; ar += 1
                else:
                    A_buf[ar, ik] = -sp; A_buf[ar, ik + 1] = cp; A_buf[ar, ip] = sp; A_buf[ar, ip + 1] = -cp
                    b_buf[ar] = -y_min; ar += 1
                    A_buf[ar, ik] = sp; A_buf[ar, ik + 1] = -cp; A_buf[ar, ip] = -sp; A_buf[ar, ip + 1] = cp
                    b_buf[ar] = y_max; ar += 1

            # Also enforce anti-crossover in landing foot heading frame psi_k
            psi_cur = float(yaws[k])
            dp_a = psi_cur - psi_prev
            if abs(math.atan2(math.sin(dp_a), math.cos(dp_a))) > 1e-3:
                cc = math.cos(psi_cur)
                sc = math.sin(psi_cur)
                rev_lim = -y_min
                if k == 0:
                    off_r1 = sc * p0x - cc * p0y
                    if feet[k] == FOOT_LEFT:
                        A_buf[ar, 0] = sc; A_buf[ar, 1] = -cc; b_buf[ar] = rev_lim + off_r1; ar += 1
                    else:
                        A_buf[ar, 0] = -sc; A_buf[ar, 1] = cc; b_buf[ar] = rev_lim - off_r1; ar += 1
                else:
                    ip = ik - 2
                    if feet[k] == FOOT_LEFT:
                        A_buf[ar, ik] = sc; A_buf[ar, ik + 1] = -cc; A_buf[ar, ip] = -sc; A_buf[ar, ip + 1] = cc
                        b_buf[ar] = rev_lim; ar += 1
                    else:
                        A_buf[ar, ik] = -sc; A_buf[ar, ik + 1] = cc; A_buf[ar, ip] = sc; A_buf[ar, ip + 1] = -cc
                        b_buf[ar] = rev_lim; ar += 1

        # 3b. Shrinking mid-swing reachability disk for 0 < phi <= 0.65 (inscribed 8-gon)
        if 0.0 < phi <= 0.65 and p_swing_xy is not None:
            r_max = max(0.01, v_swing_max * (1.0 - phi) * float(durations[0]))
            A_buf[ar : ar + 8, 0:2] = self._oct_normals
            b_buf[ar : ar + 8] = r_max + self._oct_normals @ p_swing_xy
            ar += 8

        # 3c. Relaxed polygon capture Conv(Sole_{N-1}, Sole_N) when Stage B is active (scaled by s_{N-1})
        if not exact_midpoint_capture:
            seg_x = float(lin_xy[n - 1, 0] - lin_xy[n - 2, 0])
            seg_y = float(lin_xy[n - 1, 1] - lin_xy[n - 2, 1])
            seg_len = math.hypot(seg_x, seg_y)
            if seg_len > 1e-4:
                upx, upy = seg_x / seg_len, seg_y / seg_len
            else:
                upx, upy = -math.sin(float(yaws[n - 1])), math.cos(float(yaws[n - 1]))
            uqx, uqy = -upy, upx
            par_b = s_end * max(0.08, 0.48 * seg_len)
            perp_b = s_end * 0.070
            dnx, dny = float(d_norm[n - 1][0]), float(d_norm[n - 1][1])
            jp = upx * J_cap[0] + upy * J_cap[1]
            dp = upx * dnx + upy * dny
            A_buf[ar] = jp; b_buf[ar] = par_b - dp; ar += 1
            A_buf[ar] = -jp; b_buf[ar] = par_b + dp; ar += 1
            jq = uqx * J_cap[0] + uqy * J_cap[1]
            dq_v = uqx * dnx + uqy * dny
            A_buf[ar] = jq; b_buf[ar] = perp_b - dq_v; ar += 1
            A_buf[ar] = -jq; b_buf[ar] = perp_b + dq_v; ar += 1

        # 3d. Linearized Discrete-Time CBF (DCBF) Moving-Obstacle Constraints:
        one_minus_gamma = 1.0 - self.cbf_gamma
        t_start_0 = float(t_landings[0] - durations[0])
        fb_nx, fb_ny = -math.sin(psi0), math.cos(psi0)
        for obs in obstacles:
            oox, ooy = float(obs.pos_xy[0]), float(obs.pos_xy[1])
            ovx, ovy = float(obs.vel_xy[0]), float(obs.vel_xy[1])
            orad, osv, ot0 = obs.radius, obs.sigma_v, obs.t0
            is_tall = obs.height > G1_LOW_OBS_HEIGHT_MAX

            f_nx = [0.0] * (n + 1); f_ny = [0.0] * (n + 1)
            f_beta = [0.0] * (n + 1); f_act = [False] * (n + 1)
            b_nx = [0.0] * n; b_ny = [0.0] * n
            b_beta = [0.0] * n; b_act = [False] * n

            for k in range(n + 1):
                tk = t_start_0 if k == 0 else float(t_landings[k - 1])
                dt_o = tk - ot0
                dt_o = max(dt_o, 0.0)
                ckx = oox + ovx * dt_o
                cky = ooy + ovy * dt_o
                rf_eff = orad + osv * dt_o + G1_FOOT_COLLISION_RADIUS + 0.01

                qkx = p0x if k == 0 else float(lin_xy[k - 1, 0])
                qky = p0y if k == 0 else float(lin_xy[k - 1, 1])
                dkx = qkx - ckx; dky = qky - cky
                rho = math.hypot(dkx, dky)
                if rho > 1e-6:
                    nkx, nky = dkx / rho, dky / rho
                else:
                    nkx, nky = fb_nx, fb_ny
                f_nx[k] = nkx; f_ny[k] = nky
                if k == 0:
                    f_beta[0] = nkx * (p0x - ckx) + nky * (p0y - cky) - rf_eff
                else:
                    f_beta[k] = -(nkx * ckx + nky * cky) - rf_eff
                f_act[k] = rho < rf_eff + 1.80

                if is_tall and k >= 1:
                    rb_eff = orad + osv * dt_o + G1_UPPER_BODY_RADIUS + 0.005
                    pvx = p0x if k == 1 else float(lin_xy[k - 2, 0])
                    pvy = p0y if k == 1 else float(lin_xy[k - 2, 1])
                    dbx = 0.5 * (pvx + qkx) - ckx
                    dby = 0.5 * (pvy + qky) - cky
                    rho_b = math.hypot(dbx, dby)
                    if rho_b > 1e-6:
                        nbx, nby = dbx / rho_b, dby / rho_b
                    else:
                        nbx, nby = nkx, nky
                    bi = k - 1
                    b_nx[bi] = nbx; b_ny[bi] = nby
                    if k == 1:
                        b_beta[0] = nbx * (0.5 * p0x - ckx) + nby * (0.5 * p0y - cky) - rb_eff
                    else:
                        b_beta[bi] = -(nbx * ckx + nby * cky) - rb_eff
                    b_act[bi] = rho_b < rb_eff + 1.80

            for k in range(1, n + 1):
                if k == 1 and has_lock_eq:
                    continue
                if f_act[k]:
                    ik = 2 * (k - 1)
                    A_buf[ar, ik] = -f_nx[k]; A_buf[ar, ik + 1] = -f_ny[k]
                    if k == 2:
                        h0_cap = f_beta[0]
                        if h0_cap < 0.0:
                            h0_cap = 0.0
                        elif h0_cap > 0.30:
                            h0_cap = 0.30
                        b_buf[ar] = f_beta[2] - one_minus_gamma * h0_cap
                    else:
                        b_buf[ar] = f_beta[k]
                    ar += 1
                    if k >= 3 and f_act[k - 2]:
                        ip2 = 2 * (k - 3)
                        A_buf[ar, ik] = -f_nx[k]; A_buf[ar, ik + 1] = -f_ny[k]
                        A_buf[ar, ip2] = one_minus_gamma * f_nx[k - 2]
                        A_buf[ar, ip2 + 1] = one_minus_gamma * f_ny[k - 2]
                        b_buf[ar] = f_beta[k] - one_minus_gamma * f_beta[k - 2]
                        ar += 1

            if is_tall:
                for idx_b in range(n):
                    if idx_b == 0 and has_lock_eq:
                        continue
                    if b_act[idx_b]:
                        ik = 2 * idx_b
                        hnx, hny = 0.5 * b_nx[idx_b], 0.5 * b_ny[idx_b]
                        A_buf[ar, ik] = -hnx; A_buf[ar, ik + 1] = -hny
                        if idx_b >= 1:
                            A_buf[ar, ik - 2] = -hnx; A_buf[ar, ik - 1] = -hny
                        b_buf[ar] = b_beta[idx_b]
                        ar += 1
                        if idx_b >= 1 and b_act[idx_b - 1]:
                            pnx = one_minus_gamma * 0.5 * b_nx[idx_b - 1]
                            pny = one_minus_gamma * 0.5 * b_ny[idx_b - 1]
                            A_buf[ar, ik] = -hnx; A_buf[ar, ik + 1] = -hny
                            A_buf[ar, ik - 2] = pnx - hnx; A_buf[ar, ik - 1] = pny - hny
                            if idx_b >= 2:
                                A_buf[ar, ik - 4] = pnx; A_buf[ar, ik - 3] = pny
                            b_buf[ar] = b_beta[idx_b] - one_minus_gamma * b_beta[idx_b - 1]
                            ar += 1

        if esdf is not None:
            for k, xy in enumerate(lin_xy):
                prev = p0_xy if k == 0 else lin_xy[k - 1]
                for body, query in ((False, xy), (True, 0.5 * (prev + xy))):
                    distance, normal = esdf.sample(query, p0_xy, psi0, body=body)
                    if distance >= 0.90 or np.linalg.norm(normal) <= 1e-4:
                        continue
                    ik = 2 * k
                    weight = 0.5 if body else 1.0
                    A_buf[ar, ik : ik + 2] = -weight * normal
                    b_buf[ar] = distance - esdf.radius(body) - float(normal @ query)
                    if body and k:
                        A_buf[ar, ik - 2 : ik] = -weight * normal
                    elif body:
                        b_buf[ar] += 0.5 * float(normal @ p0_xy)
                    ar += 1

        A_mat = A_buf[:ar] if ar > 0 else None
        b_vec = b_buf[:ar] if ar > 0 else None

        return solve_convex_qp_np(H, g, A_mat, b_vec, C_mat, d_vec)

    def solve(
        self,
        stance_foot: int | str,
        p_stance: np.ndarray,
        psi_stance: float,
        xi_0: np.ndarray,
        ref_steps: list[FootstepTarget],
        *,
        obstacles: list[DynamicObstacleTube] | None = None,
        t_now: float = 0.0,
        phi: float = 0.0,
        locked_step1: FootstepTarget | None = None,
        v_swing_max: float = G1_V_SWING_MAX,
        p_swing_cur: np.ndarray | None = None,
        prev_steps_xy: np.ndarray | None = None,
        prev_steps_mask: np.ndarray | None = None,
        w_prev_step_0: float = 6.0,
        w_prev_step_rest: float = 2.5,
        esdf: DualESDF | None = None,
        extend_reference: bool = False,
    ) -> DCMQPResult:
        """Solve the 4-Step DCM-DCBF Convex QP (<2 ms), with 2-Step Capture-Stop fallback."""
        t0_wall = time.perf_counter()
        f0 = parse_foot(stance_foot)
        ps = np.asarray(p_stance, dtype=np.float64)
        ground_z = float(ps[2]) if ps.size >= 3 else 0.0
        p0_xy = ps[:2].copy()
        psi0 = float(wrap_to_pi_np(psi_stance))
        xi = np.asarray(xi_0, dtype=np.float64)[:2].copy()
        obs_list = obstacles or []
        phi_c = float(np.clip(phi, 0.0, 1.0))

        if esdf is not None and self.n_steps != 4:
            raise ValueError("The dual ESDF QP requires four optimization steps")

        # Ensure exactly n_steps (default 4) reference steps
        work_refs = [s.copy() for s in ref_steps[: self.n_steps]]
        while len(work_refs) < self.n_steps:
            if not work_refs:
                nf = 1 - f0
                lat = G1_NOMINAL_STANCE_WIDTH if nf == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
                pw, _ = local_to_world_pose_np(np.array([0.0, lat, 0.0]), 0.0, ps, psi0)
                work_refs.append(FootstepTarget(foot=nf, pos=pw, yaw=psi0, step_duration=0.42, ds_duration=0.05))
            else:
                prev = work_refs[-1]
                nf = 1 - prev.foot
                lat = G1_NOMINAL_STANCE_WIDTH if nf == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
                pw, _ = local_to_world_pose_np(np.array([0.0, lat, 0.0]), 0.0, prev.pos, prev.yaw)
                work_refs.append(
                    FootstepTarget(
                        foot=nf,
                        pos=pw,
                        yaw=prev.yaw,
                        step_duration=0.42,
                        ds_duration=0.40 if len(work_refs) + 1 == self.n_steps else 0.05,
                        is_stop=(len(work_refs) + 1 == self.n_steps),
                    )
                )

        if locked_step1 is not None and phi_c > 0.65:
            work_refs[0] = locked_step1.copy()

        n = len(work_refs)
        ref_xy = np.array([s.xy for s in work_refs], dtype=np.float64)
        feet = [s.foot for s in work_refs]
        yaws = np.array([s.yaw for s in work_refs], dtype=np.float64)
        # Clamp per-step yaw transitions to training-aligned asymmetric bounds (inward -0.22, outward +0.45)
        for k in range(n):
            if k == 0 and locked_step1 is not None and phi_c > 0.65:
                continue
            psi_prev = psi0 if k == 0 else float(yaws[k - 1])
            sign_y = 1.0 if feet[k] == FOOT_LEFT else -1.0
            dpsi = float(wrap_to_pi_np(float(yaws[k]) - psi_prev))
            dpsi_c = sign_y * float(np.clip(sign_y * dpsi, -G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD))
            yaws[k] = float(wrap_to_pi_np(psi_prev + dpsi_c))
        durations = np.array([float(np.clip(s.step_duration, 0.30, 0.55)) for s in work_refs], dtype=np.float64)
        ds_durations = np.array([max(0.0, float(s.ds_duration)) for s in work_refs], dtype=np.float64)

        t_landings = np.zeros(n, dtype=np.float64)
        t_acc = float(t_now)
        for k in range(n):
            dt_sw = (1.0 - phi_c) * durations[0] if k == 0 else durations[k]
            t_acc += max(0.02, dt_sw)
            t_landings[k] = t_acc
            t_acc += work_refs[k].ds_duration

        locked_xy = locked_step1.xy.copy() if (locked_step1 is not None and phi_c > 0.65) else None
        sw_xy = np.asarray(p_swing_cur, dtype=np.float64)[:2] if p_swing_cur is not None else None

        prev_xy_use: np.ndarray | None = None
        prev_w_use: np.ndarray | None = None
        if prev_steps_xy is not None:
            p_raw = np.asarray(prev_steps_xy, dtype=np.float64)
            if p_raw.size > 0:
                if p_raw.ndim == 1:
                    if p_raw.size < 2:
                        raise ValueError(f"prev_steps_xy 1D must have >= 2 elements, got shape {p_raw.shape}.")
                    p_raw = p_raw[None, :2]
                elif p_raw.ndim == 2 and p_raw.shape[1] >= 2:
                    p_raw = p_raw[:, :2]
                else:
                    raise ValueError(f"Expected prev_steps_xy shape (L, 2+), got {p_raw.shape}.")
                l_prev = min(int(p_raw.shape[0]), n)
                if l_prev > 0:
                    prev_xy_use = p_raw[:l_prev].copy()
                    prev_w_use = np.zeros(l_prev, dtype=np.float64)
                    mask_arr = (
                        None
                        if prev_steps_mask is None
                        else np.asarray(prev_steps_mask).reshape(-1)
                    )
                    w0 = max(0.0, float(w_prev_step_0))
                    wr = max(0.0, float(w_prev_step_rest))
                    for k_p in range(l_prev):
                        if k_p == 0 and locked_xy is not None:
                            continue
                        if mask_arr is not None and (k_p >= mask_arr.size or float(mask_arr[k_p]) <= 0.0):
                            continue
                        if np.all(np.isfinite(prev_xy_use[k_p])):
                            prev_w_use[k_p] = w0 if k_p == 0 else wr
                    if not bool(np.any(prev_w_use > 0.0)):
                        prev_xy_use = None
                        prev_w_use = None

        lin_xy = ref_xy.copy()
        z_sol = np.zeros(2 * n, dtype=np.float64)
        feasible = False

        # Sequential DCBF re-linearization passes (1 pass without obstacles, sqp_passes with obstacles)
        n_passes = self.sqp_passes if obs_list or esdf is not None else 1
        for exact_mid in (True, False):
            lin_xy = ref_xy.copy()
            pass_ok = True
            for _ in range(n_passes):
                z_cand, ok = self._assemble_and_solve_pass(
                    p0_xy,
                    psi0,
                    f0,
                    xi,
                    ref_xy,
                    lin_xy,
                    yaws,
                    feet,
                    durations,
                    ds_durations,
                    t_landings,
                    obs_list,
                    phi=phi_c,
                    locked_p1_xy=locked_xy,
                    v_swing_max=v_swing_max,
                    p_swing_xy=sw_xy,
                    exact_midpoint_capture=exact_mid,
                    prev_xy=prev_xy_use,
                    prev_w=prev_w_use,
                    esdf=esdf,
                )
                if not ok:
                    pass_ok = False
                    break
                z_sol = z_cand
                pts_cand = z_sol.reshape(n, 2)
                if float(np.max(np.abs(pts_cand - lin_xy))) < 0.015:
                    lin_xy = pts_cand.copy()
                    break
                # Skip 2nd DCBF re-linearization pass when all footsteps are far from every obstacle
                if n_passes > 1 and obs_list and esdf is None:
                    all_far = True
                    for kk in range(n):
                        tkk = float(t_landings[kk])
                        pkx, pky = float(pts_cand[kk, 0]), float(pts_cand[kk, 1])
                        for ob in obs_list:
                            dto = max(0.0, tkk - ob.t0)
                            rc = ob.radius + ob.sigma_v * dto + (G1_UPPER_BODY_RADIUS if ob.height > G1_LOW_OBS_HEIGHT_MAX else G1_FOOT_COLLISION_RADIUS) + 0.15
                            if math.hypot(pkx - (float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dto), pky - (float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dto)) < rc:
                                all_far = False
                                break
                        if not all_far:
                            break
                    if all_far:
                        lin_xy = pts_cand.copy()
                        break
                lin_xy = pts_cand.copy()
            if pass_ok and esdf is not None:
                pass_ok = esdf.clearance(z_sol.reshape(n, 2), p0_xy, psi0) >= -1e-3
            if pass_ok:
                feasible = True
                break

        # Verify true nonlinear obstacle clearance on QP output (reject if squeezed through narrow gap)
        if feasible and obs_list:
            pts = z_sol.reshape(n, 2)
            for k in range(n):
                if k == 0 and locked_xy is not None and esdf is None:
                    continue
                tk = float(t_landings[k])
                for obs in obs_list:
                    foot_clear = obs.signed_distance(pts[k], tk, clearance=G1_FOOT_COLLISION_RADIUS - 0.005)
                    prev = p0_xy if k == 0 else pts[k - 1]
                    body_collision = (
                        esdf is not None and obs.height > G1_LOW_OBS_HEIGHT_MAX
                        and obs.signed_distance(0.5 * (prev + pts[k]), tk, clearance=G1_UPPER_BODY_RADIUS) < -1e-3
                    )
                    if foot_clear < -1e-3 or body_collision:
                        feasible = False
                        break
                if not feasible:
                    break

        if not feasible:
            fb_steps, fb_xi = compute_capture_stop_fallback(
                f0,
                ps,
                psi0,
                xi,
                obstacles=obs_list,
                t_now=t_now,
                phi=phi_c,
                locked_step1=locked_step1,
                v_swing_max=v_swing_max,
                p_swing_cur=p_swing_cur,
                omega_0=self.omega_0,
            )
            elapsed_ms = (time.perf_counter() - t0_wall) * 1e3
            return DCMQPResult(
                steps=fb_steps,
                xi_traj=fb_xi,
                feasible=False,
                used_capture_stop=True,
                solve_time_ms=elapsed_ms,
            )

        pts_opt = z_sol.reshape(n, 2)
        xi_traj = self.compute_dcm_trajectory(xi, pts_opt, durations, ds_durations)

        out_steps: list[FootstepTarget] = []
        t_cur = float(t_now)
        for k in range(n):
            ref_s = work_refs[k]
            dt_sw = (1.0 - phi_c) * durations[0] if k == 0 else durations[k]
            t_end = t_cur + max(0.02, dt_sw) + ref_s.ds_duration
            out_steps.append(
                FootstepTarget(
                    foot=feet[k],
                    pos=np.array([pts_opt[k, 0], pts_opt[k, 1], ground_z], dtype=np.float64),
                    yaw=float(yaws[k]),
                    step_duration=float(durations[k]),
                    ds_duration=ref_s.ds_duration,
                    is_stop=bool(ref_s.is_stop or (k == n - 1 and not (extend_reference and len(ref_steps) > n))),
                    t_start=t_cur,
                    t_end=t_end,
                )
            )
            t_cur = t_end

        elapsed_ms = (time.perf_counter() - t0_wall) * 1e3
        return DCMQPResult(
            steps=out_steps,
            xi_traj=xi_traj,
            feasible=True,
            used_capture_stop=False,
            solve_time_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# End-to-End CPU Hierarchical Footstep Planner -> Canonical 17-D g_step
# ---------------------------------------------------------------------------


class HierarchicalFootstepPlanner:
    """CPU Hierarchical Local Discrete Footstep Planner for Unitree G1 (PC2 Orin NX).

    Integrates:
      1. ``HybridGoalAnchor`` (``FAST-LIO2`` -> ``<=1.5 m`` D435i visual lock -> ``<=0.35 m / 0.30 s``
         blind-spot stance-foot FK freeze) + ``compute_manipulation_terminal_stance``;
      2. ``SpatiotemporalFootstepAStar`` (10-20 Hz discrete topological & timing search);
      3. ``DCMFootstepQP`` (20-50 Hz ``< 2 ms`` 4-Step DCM-DCBF Convex QP + 2-Step Capture-Stop);
      4. ``MidSwingTargetLock`` (``phi <= 0.65`` shrinking box, ``phi > 0.70`` strict freeze)
         -> canonical 17-D ``g_step``.
    """

    def __init__(
        self,
        *,
        astar_period_s: float = 0.08,  # ~12.5 Hz Stage-1 replanning
        omega_0: float = G1_OMEGA_0,
        cbf_gamma: float = 0.80,
        v_swing_max: float = G1_V_SWING_MAX,
        pos_stop_tol: float = 0.025,
        yaw_stop_tol: float = math.radians(2.5),
        dcm_stop_tol: float = 0.08,
        lock_waist: bool = False,
        async_astar: bool = False,
    ) -> None:
        self.astar_period_s = float(max(0.0, astar_period_s))
        self.omega_0 = float(omega_0)
        self.v_swing_max = float(v_swing_max)
        self.pos_stop_tol = float(pos_stop_tol)
        self.yaw_stop_tol = float(yaw_stop_tol)
        self.dcm_stop_tol = float(dcm_stop_tol)
        self.async_astar = bool(async_astar)

        self.anchor = HybridGoalAnchor(lock_waist=lock_waist)
        self.astar = SpatiotemporalFootstepAStar(omega_0=omega_0)
        self.qp = DCMFootstepQP(omega_0=omega_0, cbf_gamma=cbf_gamma)
        self.target_lock = MidSwingTargetLock(v_swing_max=v_swing_max)

        self._obj_goal_lio: tuple[np.ndarray, float] | None = None
        self._terminal_stance: ManipulationTerminalStance | None = None
        self._direct_goal_pair: tuple[np.ndarray, float, np.ndarray, float] | None = None
        self._obstacles: list[DynamicObstacleTube] = []
        self._cached_astar_steps: list[FootstepTarget] = []
        self._last_astar_time: float = -1e9
        self._last_stance_foot: int | None = None
        self._in_ds_stop: bool = False

        # Double-buffered background 10-20 Hz A* worker state (active only when async_astar=True)
        self._bg_lock = threading.Lock()
        self._bg_event = threading.Event()
        self._bg_stop = threading.Event()
        self._bg_req: tuple | None = None
        self._bg_req_seq: int = 0
        self._bg_result: tuple[int, int, list[FootstepTarget]] | None = None
        self._bg_consumed_seq: int = 0
        self._bg_thread: threading.Thread | None = None
        if self.async_astar:
            self._start_astar_worker()

    def _start_astar_worker(self) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._bg_stop.clear()
        self._bg_thread = threading.Thread(
            target=self._astar_worker_loop,
            name="footstep-astar-worker",
            daemon=True,
        )
        self._bg_thread.start()

    def _astar_worker_loop(self) -> None:
        min_period = max(0.0, min(self.astar_period_s, 0.10))
        while not self._bg_stop.is_set():
            triggered = self._bg_event.wait(timeout=0.05)
            if self._bg_stop.is_set():
                break
            if not triggered:
                continue
            with self._bg_lock:
                req = self._bg_req
                self._bg_req = None
                self._bg_event.clear()
            if req is None:
                continue
            t_run = time.perf_counter()
            (
                req_seq, stance_foot, ps, psis, psw, psisw, xi,
                gL_pos, gL_yaw, gR_pos, gR_yaw, obs_copy, t_now,
                phi_c, locked_copy, v_sw_max, p_sw_cur,
            ) = req
            res = self.astar.search(
                stance_foot,
                ps,
                psis,
                psw,
                psisw,
                xi,
                gL_pos,
                gL_yaw,
                gR_pos,
                gR_yaw,
                obstacles=obs_copy,
                t_start=t_now,
                phi=phi_c,
                locked_step1=locked_copy,
                v_swing_max=v_sw_max,
                p_swing_cur=p_sw_cur,
                min_steps=4,
            )
            with self._bg_lock:
                if self._bg_result is None or req_seq >= self._bg_result[0]:
                    self._bg_result = (req_seq, stance_foot, res.steps)
            elapsed = time.perf_counter() - t_run
            if min_period > elapsed and not self._bg_stop.is_set():
                self._bg_stop.wait(timeout=min(min_period - elapsed, 0.02))

    def _submit_astar_async(
        self,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        psw: np.ndarray,
        psisw: float,
        xi: np.ndarray,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
        t_now: float,
        phi_c: float,
        locked_step1: FootstepTarget | None,
        p_sw_cur: np.ndarray,
    ) -> None:
        if self._bg_thread is None or not self._bg_thread.is_alive():
            self._start_astar_worker()
        obs_snap = [
            DynamicObstacleTube(
                pos_xy=o.pos_xy.copy(),
                vel_xy=o.vel_xy.copy(),
                radius=o.radius,
                sigma_v=o.sigma_v,
                t0=o.t0,
                height=o.height,
                obs_id=o.obs_id,
            )
            for o in self._obstacles
        ]
        locked_snap = None if locked_step1 is None else locked_step1.copy()
        with self._bg_lock:
            self._bg_req_seq += 1
            self._bg_req = (
                self._bg_req_seq,
                stance_foot,
                ps.copy(),
                float(psis),
                psw.copy(),
                float(psisw),
                xi.copy(),
                goal_L[0].copy(),
                float(goal_L[1]),
                goal_R[0].copy(),
                float(goal_R[1]),
                obs_snap,
                float(t_now),
                float(phi_c),
                locked_snap,
                float(self.v_swing_max),
                p_sw_cur.copy(),
            )
            self._bg_event.set()

    def _harvest_astar_async(self, stance_foot: int) -> bool:
        expected_swing = 1 - stance_foot
        with self._bg_lock:
            res = self._bg_result
            if res is None or res[0] <= self._bg_consumed_seq:
                return False
            req_seq, res_stance, steps = res
            if res_stance != stance_foot or not steps or steps[0].foot != expected_swing:
                return False
            self._bg_consumed_seq = req_seq
            self._cached_astar_steps = [s.copy() for s in steps]
            return True

    def stop(self, timeout_s: float = 1.0) -> None:
        """Stop the optional background A* worker thread cleanly."""
        self._bg_stop.set()
        self._bg_event.set()
        th = self._bg_thread
        if th is not None and th.is_alive():
            th.join(timeout=max(0.05, float(timeout_s)))
        self._bg_thread = None

    def close(self) -> None:
        """Alias for ``stop()`` for deterministic resource teardown."""
        self.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset(self) -> None:
        self.anchor.reset()
        self.target_lock.reset()
        self._cached_astar_steps = []
        self._last_astar_time = -1e9
        self._last_stance_foot = None
        self._in_ds_stop = False
        with self._bg_lock:
            self._bg_req = None
            self._bg_result = None
            self._bg_consumed_seq = self._bg_req_seq

    def set_manipulation_goal(
        self,
        obj_pos_xy: np.ndarray,
        obj_yaw: float,
        approach_pos_xy: np.ndarray | None = None,
        *,
        standoff_nominal: float = 0.44,
        stagger_x: float = 0.08,
        stance_width: float = 0.24,
    ) -> ManipulationTerminalStance:
        """Set manipulation object goal and initialize hybrid visual/LIO anchor."""
        self.reset()
        p_obj = np.asarray(obj_pos_xy, dtype=np.float64)
        p_obj_3d = np.array([p_obj[0], p_obj[1], 0.0], dtype=np.float64) if p_obj.size == 2 else p_obj[:3].copy()
        psi_obj = float(wrap_to_pi_np(obj_yaw))
        self.anchor.standoff_nominal = float(standoff_nominal)
        self.anchor.stagger_x = float(stagger_x)
        self.anchor.stance_width = float(stance_width)
        if approach_pos_xy is not None:
            self.anchor._initial_approach_xy = np.asarray(approach_pos_xy, dtype=np.float64)[:2].copy()

        self._obj_goal_lio = (p_obj_3d, psi_obj)
        self._direct_goal_pair = None
        self._terminal_stance = compute_manipulation_terminal_stance(
            p_obj_3d[:2],
            psi_obj,
            approach_pos_xy=approach_pos_xy,
            standoff_nominal=standoff_nominal,
            stagger_x=stagger_x,
            stance_width=stance_width,
            lock_waist=self.anchor.lock_waist,
            obstacles=self._obstacles,
        )
        return self._terminal_stance

    def set_terminal_stance(
        self,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
    ) -> None:
        """Directly specify dual-foot terminal stance ``(p_L*, psi_L*, p_R*, psi_R*)``."""
        self.reset()
        pL = np.asarray(p_left, dtype=np.float64)
        pR = np.asarray(p_right, dtype=np.float64)
        pL3 = np.array([pL[0], pL[1], 0.0], dtype=np.float64) if pL.size == 2 else pL[:3].copy()
        pR3 = np.array([pR[0], pR[1], 0.0], dtype=np.float64) if pR.size == 2 else pR[:3].copy()
        self._direct_goal_pair = (pL3, float(wrap_to_pi_np(psi_left)), pR3, float(wrap_to_pi_np(psi_right)))
        self._obj_goal_lio = None
        self._terminal_stance = None

    def set_obstacles(self, obstacles: list[DynamicObstacleTube]) -> None:
        self._obstacles = list(obstacles)
        self._last_astar_time = -1e9  # trigger fresh A* topological check

    @property
    def terminal_stance(self) -> ManipulationTerminalStance | None:
        return self._terminal_stance

    def is_at_terminal_stance(
        self,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
        xi_0: np.ndarray,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
    ) -> bool:
        eL = float(math.hypot(float(p_left[0] - goal_L[0][0]), float(p_left[1] - goal_L[0][1])))
        if eL > self.pos_stop_tol:
            return False
        eR = float(math.hypot(float(p_right[0] - goal_R[0][0]), float(p_right[1] - goal_R[0][1])))
        if eR > self.pos_stop_tol:
            return False
        aL = abs(float(wrap_to_pi_np(psi_left - goal_L[1])))
        if aL > self.yaw_stop_tol:
            return False
        aR = abs(float(wrap_to_pi_np(psi_right - goal_R[1])))
        if aR > self.yaw_stop_tol:
            return False
        zmp_margin = dual_foot_zmp_margin(p_left[:2], psi_left, p_right[:2], psi_right, xi_0)
        return zmp_margin >= -0.01

    def plan_step(
        self,
        mode: int | str,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
        *,
        phi: float = 0.0,
        xi_dcm: np.ndarray | None = None,
        com_pos_xy: np.ndarray | None = None,
        com_vel_xy: np.ndarray | None = None,
        t_now: float = 0.0,
        p_swing_est: np.ndarray | None = None,
        vis_obj_rel_stance: tuple[np.ndarray, float] | None = None,
        vis_obj_world: tuple[np.ndarray, float] | None = None,
        vis_valid: bool | None = None,
        fk_step_delta: tuple[np.ndarray, float] | None = None,
        obstacles: list[DynamicObstacleTube] | None = None,
        step_id: int | None = None,
        force_astar: bool = False,
        ds_canonical_u2: bool = False,
    ) -> FootstepPlan:
        """Execute one hierarchical planning cycle and emit ``FootstepPlan`` + 17-D ``g_step``."""
        t0_wall = time.perf_counter()
        req_mode = parse_mode(mode)
        pL = np.asarray(p_left, dtype=np.float64)
        pR = np.asarray(p_right, dtype=np.float64)
        pL3 = np.array([pL[0], pL[1], 0.0], dtype=np.float64) if pL.size == 2 else pL[:3].copy()
        pR3 = np.array([pR[0], pR[1], 0.0], dtype=np.float64) if pR.size == 2 else pR[:3].copy()
        psiL = float(wrap_to_pi_np(psi_left))
        psiR = float(wrap_to_pi_np(psi_right))
        phi_c = float(np.clip(phi, 0.0, 1.0))

        if obstacles is not None:
            self._obstacles = list(obstacles)

        # Estimate internal DCM capture point xi_0 (never exposed in 17-D g_step!)
        if xi_dcm is not None:
            xi = np.asarray(xi_dcm, dtype=np.float64)[:2].copy()
        elif com_pos_xy is not None and com_vel_xy is not None:
            xi = np.asarray(com_pos_xy, dtype=np.float64)[:2] + np.asarray(com_vel_xy, dtype=np.float64)[:2] / self.omega_0
        else:
            xi = 0.5 * (pL3[:2] + pR3[:2])

        # Determine active stance & swing foot
        if req_mode == MODE_LEFT_SWING:
            stance_foot = FOOT_RIGHT
            ps, psis = pR3, psiR
            psw, psisw = pL3, psiL
        elif req_mode == MODE_RIGHT_SWING:
            stance_foot = FOOT_LEFT
            ps, psis = pL3, psiL
            psw, psisw = pR3, psiR
        else:
            stance_foot = FOOT_LEFT
            ps, psis = pL3, psiL
            psw, psisw = pR3, psiR

        # 1. Update Goal Anchor (Hybrid LIO / D435i / Blind-Spot FK)
        anchor_source = "direct"
        if self._obj_goal_lio is not None:
            est_dist = float(math.hypot(float(self._obj_goal_lio[0][0] - ps[0]), float(self._obj_goal_lio[0][1] - ps[1])))
            est_time = max(0.0, (est_dist - self.anchor.standoff_nominal) / 0.45)
            anc: AnchorState = self.anchor.update(
                ps,
                psis,
                stance_foot,
                self._obj_goal_lio[0],
                self._obj_goal_lio[1],
                vis_obj_rel_stance=vis_obj_rel_stance,
                vis_obj_world=vis_obj_world,
                vis_valid=vis_valid,
                fk_step_delta=fk_step_delta,
                time_to_goal=est_time,
                obstacles=self._obstacles,
                t_eval=t_now,
            )
            self._terminal_stance = anc.terminal_stance
            goal_L = (anc.terminal_stance.p_left, anc.terminal_stance.psi_left)
            goal_R = (anc.terminal_stance.p_right, anc.terminal_stance.psi_right)
            anchor_source = anc.source
        elif self._direct_goal_pair is not None:
            goal_L = (self._direct_goal_pair[0], self._direct_goal_pair[1])
            goal_R = (self._direct_goal_pair[2], self._direct_goal_pair[3])
        else:
            goal_L = (pL3.copy(), psiL)
            goal_R = (pR3.copy(), psiR)

        # 2. Check DS-stop convergence when at step boundary or already in DS-stop
        at_goal = self.is_at_terminal_stance(pL3, psiL, pR3, psiR, xi, goal_L, goal_R)
        if req_mode == MODE_DS_STOP or (at_goal and (phi_c <= 0.05 or phi_c >= 0.98)):
            self._in_ds_stop = True
            self.target_lock.reset()
            stance_L = FootstepTarget(foot=FOOT_LEFT, pos=pL3, yaw=psiL, step_duration=0.0, ds_duration=0.40, is_stop=True)
            hold_R = FootstepTarget(foot=FOOT_RIGHT, pos=goal_R[0].copy(), yaw=goal_R[1], step_duration=0.0, ds_duration=0.40, is_stop=True)
            hold_L = FootstepTarget(foot=FOOT_LEFT, pos=goal_L[0].copy(), yaw=goal_L[1], step_duration=0.0, ds_duration=0.40, is_stop=True)
            plan = FootstepPlan(
                mode=MODE_DS_STOP,
                stance_foot=stance_L,
                steps=[hold_R, hold_L],
                phi=1.0,
                t_rem=0.0,
                xi_0=xi.copy(),
                xi_traj=xi[None, :].copy(),
                qp_feasible=True,
                used_capture_stop=False,
                mid_swing_frozen=True,
                anchor_source=anchor_source,
            )
            plan.g_step = plan.to_g_step(pL3, psiL, ds_canonical_u2=ds_canonical_u2)
            plan.solve_time_ms = (time.perf_counter() - t0_wall) * 1e3
            return plan

        self._in_ds_stop = False

        # Reconstruct current locked step 1 in world frame if mid-swing frozen
        locked_step1: FootstepTarget | None = None
        if (
            self.target_lock.locked_u1_local is not None
            and self.target_lock._active_mode == req_mode
            and phi_c >= self.target_lock._last_phi - 0.25
            and phi_c > 0.65
        ):
            pw_lock, psiw_lock = local_to_world_pose_np(
                self.target_lock.locked_u1_local,
                self.target_lock.locked_u1_yaw,
                ps,
                psis,
            )
            locked_step1 = FootstepTarget(
                foot=1 - stance_foot,
                pos=pw_lock,
                yaw=float(psiw_lock),
                step_duration=self.target_lock.locked_t1,
                ds_duration=0.05,
            )

        # Estimate current swing foot world position for shrinking reachability disk
        if p_swing_est is not None:
            p_sw_cur = np.asarray(p_swing_est, dtype=np.float64)
            p_sw_cur = np.array([p_sw_cur[0], p_sw_cur[1], ps[2]], dtype=np.float64) if p_sw_cur.size == 2 else p_sw_cur[:3]
        elif self.target_lock.locked_u1_local is not None and self.target_lock._active_mode == req_mode and phi_c >= self.target_lock._last_phi - 0.25:
            sw_loc = self.target_lock.estimate_swing_pos_local(phi_c)
            p_sw_cur, _ = local_to_world_pose_np(sw_loc, 0.0, ps, psis)
        else:
            p_sw_cur = psw.copy()

        # 3. Stage 1: 10-20 Hz Anytime Spatiotemporal A* (synchronous or background double-buffered worker)
        expected_swing = 1 - stance_foot
        if self.async_astar and not force_astar:
            self._harvest_astar_async(stance_foot)
            if (
                self._cached_astar_steps
                and self._cached_astar_steps[0].foot != expected_swing
                and len(self._cached_astar_steps) >= 2
                and self._cached_astar_steps[1].foot == expected_swing
            ):
                # Warm-shift cached horizon on stance switch so control tick never stalls on graph search
                self._cached_astar_steps = self._cached_astar_steps[1:]

        need_astar = (
            force_astar
            or not self._cached_astar_steps
            or stance_foot != self._last_stance_foot
            or (t_now - self._last_astar_time) >= self.astar_period_s
            or (self._cached_astar_steps and self._cached_astar_steps[0].foot != expected_swing)
        )
        if need_astar:
            if (
                self.async_astar
                and not force_astar
                and self._cached_astar_steps
                and self._cached_astar_steps[0].foot == expected_swing
            ):
                self._submit_astar_async(
                    stance_foot, ps, psis, psw, psisw, xi, goal_L, goal_R, t_now, phi_c, locked_step1, p_sw_cur
                )
                self._last_astar_time = t_now
                self._last_stance_foot = stance_foot
            else:
                astar_res = self.astar.search(
                    stance_foot,
                    ps,
                    psis,
                    psw,
                    psisw,
                    xi,
                    goal_L[0],
                    goal_L[1],
                    goal_R[0],
                    goal_R[1],
                    obstacles=self._obstacles,
                    t_start=t_now,
                    phi=phi_c,
                    locked_step1=locked_step1,
                    v_swing_max=self.v_swing_max,
                    p_swing_cur=p_sw_cur,
                    min_steps=4,
                )
                self._cached_astar_steps = astar_res.steps
                self._last_astar_time = t_now
                self._last_stance_foot = stance_foot
                if self.async_astar:
                    self._submit_astar_async(
                        stance_foot, ps, psis, psw, psisw, xi, goal_L, goal_R, t_now, phi_c, locked_step1, p_sw_cur
                    )

        # Terminal closing snap: if current stance foot is already at its terminal target and the swing foot
        # can directly step onto its terminal target with capturable touchdown DCM inside Conv(Sole_L, Sole_R),
        # execute that exact closing step into DS-stop without 4-step single-support limit-cycle rocking!
        goal_stance = goal_L if stance_foot == FOOT_LEFT else goal_R
        goal_swing = goal_R if stance_foot == FOOT_LEFT else goal_L
        e_stance_pos = float(math.hypot(float(ps[0] - goal_stance[0][0]), float(ps[1] - goal_stance[0][1])))
        e_stance_yaw = abs(float(wrap_to_pi_np(psis - goal_stance[1])))
        closing_snap_steps: list[FootstepTarget] | None = None
        if (
            e_stance_pos <= self.pos_stop_tol
            and e_stance_yaw <= self.yaw_stop_tol
            and (locked_step1 is None or phi_c <= 0.65)
            and check_step_kinematics(
                ps[0], ps[1], psis, stance_foot, goal_swing[0][0], goal_swing[0][1], goal_swing[1], 1 - stance_foot
            )
        ):
            t_close = 0.42
            dt_rem_c = max(0.0, (1.0 - phi_c) * t_close)
            if dt_rem_c > 1e-3:
                b_c = math.exp(self.omega_0 * dt_rem_c)
                bm1_c = max(b_c - 1.0, 1e-6)
                xi_nom_c = ps[:2] + b_c * (xi - ps[:2])
                mid_goal_xy = 0.5 * (goal_L[0][:2] + goal_R[0][:2])
                err_c = rot2d_np(-psis) @ ((xi_nom_c - mid_goal_xy) / bm1_c)
                dr_c = rot2d_np(psis) @ np.array(
                    [float(np.clip(err_c[0], -0.075, 0.075)), float(np.clip(err_c[1], -0.035, 0.035))]
                )
                xi_td_c = xi_nom_c - bm1_c * dr_c
            else:
                xi_td_c = xi.copy()

            zmp_td = dual_foot_zmp_margin(goal_L[0][:2], goal_L[1], goal_R[0][:2], goal_R[1], xi_td_c)
            obs_ok = all(
                obs.signed_distance(goal_swing[0][:2], t_now + dt_rem_c, clearance=G1_FOOT_COLLISION_RADIUS) >= 0.0
                for obs in self._obstacles
            )
            if zmp_td >= 0.0 and obs_ok:
                close_s1 = FootstepTarget(
                    foot=1 - stance_foot,
                    pos=goal_swing[0].copy(),
                    yaw=goal_swing[1],
                    step_duration=t_close,
                    ds_duration=0.40,
                    is_stop=True,
                    t_start=t_now,
                    t_end=t_now + dt_rem_c + 0.40,
                )
                close_s2 = FootstepTarget(
                    foot=stance_foot,
                    pos=goal_stance[0].copy(),
                    yaw=goal_stance[1],
                    step_duration=0.32,
                    ds_duration=0.40,
                    is_stop=True,
                    t_start=close_s1.t_end,
                    t_end=close_s1.t_end + 0.72,
                )
                closing_snap_steps = [close_s1, close_s2]

        # 4. Stage 2: 20-50 Hz <2 ms 4-Step DCM-DCBF Convex QP
        # Predict touchdown DCM xi_td1 at the end of current stance on ps (with bounded G1 sole CoP pushoff).
        # Keep T_1 fixed to target_lock.locked_t1 once mid-swing has started for the active step.
        same_active_step = (
            self.target_lock.locked_u1_local is not None
            and self.target_lock._active_mode == req_mode
            and (step_id is None or self.target_lock._active_step_id is None or step_id == self.target_lock._active_step_id)
            and phi_c >= self.target_lock._last_phi - 0.25
        )
        if same_active_step:
            t_cur_step = self.target_lock.locked_t1
        elif self._cached_astar_steps:
            t_cur_step = self._cached_astar_steps[0].step_duration
        else:
            t_cur_step = 0.42
        # Exact zero-CoP equilibrium touchdown DCM xi_eq for the reference step chain:
        #   xi_eq = sum_{k=0}^{n-2} (s_k - s_{k+1}) * p_k + s_{n-1} * 0.5 * (p_{n-2} + p_{n-1})
        # Targeting xi_eq (rather than p_1 directly) puts xi_td1 in the center of the feasible
        # 4-step alternating-leg capture region (e.g. shifted inward toward p_2 laterally).
        def _ref_chain_xi_eq(refs_seq: list[FootstepTarget], lock_s1: FootstepTarget | None) -> tuple[float, float, float]:
            m_len = min(len(refs_seq), self.qp.n_steps)
            if m_len == 0:
                return float(ps[0]), float(ps[1]), 0.78
            r_pts: list[tuple[float, float]] = []
            r_durs: list[float] = []
            r_ds: list[float] = []
            for j_r in range(m_len):
                st_j = lock_s1 if (j_r == 0 and lock_s1 is not None and phi_c > 0.65) else refs_seq[j_r]
                r_pts.append((float(st_j.pos[0]), float(st_j.pos[1])))
                r_durs.append(float(np.clip(st_j.step_duration, 0.30, 0.55)))
                r_ds.append(max(0.0, float(st_j.ds_duration)))
            if m_len == 1:
                return r_pts[0][0], r_pts[0][1], 0.78
            s_cur = 1.0
            s_first = 1.0
            ex_acc = 0.0
            ey_acc = 0.0
            for j_r in range(m_len - 1):
                s_nxt = s_cur * math.exp(-self.omega_0 * (r_durs[j_r + 1] + r_ds[j_r]))
                if j_r == 0:
                    s_first = s_nxt
                wj = s_cur - s_nxt
                ex_acc += wj * r_pts[j_r][0]
                ey_acc += wj * r_pts[j_r][1]
                s_cur = s_nxt
            ex_acc += s_cur * 0.5 * (r_pts[-2][0] + r_pts[-1][0])
            ey_acc += s_cur * 0.5 * (r_pts[-2][1] + r_pts[-1][1])
            return ex_acc, ey_acc, max(1.0 - s_first, 1e-6)

        dt_rem_stance = max(0.0, (1.0 - phi_c) * t_cur_step)
        if dt_rem_stance > 1e-3 and self._cached_astar_steps:
            b_rem = math.exp(self.omega_0 * dt_rem_stance)
            bm1_rem = max(b_rem - 1.0, 1e-6)
            xi_nom_x = float(ps[0]) + b_rem * (float(xi[0]) - float(ps[0]))
            xi_nom_y = float(ps[1]) + b_rem * (float(xi[1]) - float(ps[1]))
            eq_x, eq_y, alpha_cop_1 = _ref_chain_xi_eq(self._cached_astar_steps, locked_step1)
            cp_s = math.cos(psis)
            sp_s = math.sin(psis)
            ex_w = (xi_nom_x - eq_x) / bm1_rem
            ey_w = (xi_nom_y - eq_y) / bm1_rem
            drx_l = min(0.075, max(-0.075, cp_s * ex_w + sp_s * ey_w))
            dry_l = min(0.035, max(-0.035, -sp_s * ex_w + cp_s * ey_w))
            xi_td_for_qp = np.array(
                [
                    xi_nom_x - bm1_rem * (cp_s * drx_l - sp_s * dry_l),
                    xi_nom_y - bm1_rem * (sp_s * drx_l + cp_s * dry_l),
                ],
                dtype=np.float64,
            )
        else:
            xi_td_for_qp = xi.copy()
            eq_x, eq_y, alpha_cop_1 = _ref_chain_xi_eq(self._cached_astar_steps, locked_step1)

        if closing_snap_steps is not None:
            planned_steps = closing_snap_steps
            qp_feasible = True
            used_capture_stop = False
            xi_traj_out = np.vstack([xi, xi_td_for_qp])
        else:
            qp_refs = self._cached_astar_steps
            if same_active_step and qp_refs and abs(qp_refs[0].step_duration - t_cur_step) > 1e-9:
                qp_refs = [s.copy() for s in qp_refs]
                qp_refs[0].step_duration = t_cur_step
            qp_res = self.qp.solve(
                stance_foot,
                ps,
                psis,
                xi_td_for_qp,
                qp_refs,
                obstacles=self._obstacles,
                t_now=t_now,
                phi=phi_c,
                locked_step1=locked_step1,
                v_swing_max=self.v_swing_max,
                p_swing_cur=p_sw_cur,
            )
            # If zero-CoP point-foot QP falls back (e.g. locked p_1 during phi > 0.65 or tight initial
            # lateral reach), account for bounded finite-sole ankle CoP authority dr_1 in [-0.075, 0.075]
            # x [-0.035, 0.035] on p_1 toward xi_eq before declaring an emergency capture-stop brake:
            #   (p_1 + dr_1) + b_1 * (xi_td1 - p_1 - dr_1) == p_1 + b_1 * (xi_td_eff - p_1)
            #   where xi_td_eff = xi_td1 - (1 - 1/b_1) * dr_1.
            if qp_res.used_capture_stop and qp_refs:
                ref0 = locked_step1 if (locked_step1 is not None and phi_c > 0.65) else qp_refs[0]
                c1_r = math.cos(float(ref0.yaw))
                s1_r = math.sin(float(ref0.yaw))
                dx_td = float(xi_td_for_qp[0]) - eq_x
                dy_td = float(xi_td_for_qp[1]) - eq_y
                dr1_lx = min(0.075, max(-0.075, (c1_r * dx_td + s1_r * dy_td) / alpha_cop_1))
                dr1_ly = min(0.035, max(-0.035, (-s1_r * dx_td + c1_r * dy_td) / alpha_cop_1))
                xi_td_cop = np.array(
                    [
                        float(xi_td_for_qp[0]) - alpha_cop_1 * (c1_r * dr1_lx - s1_r * dr1_ly),
                        float(xi_td_for_qp[1]) - alpha_cop_1 * (s1_r * dr1_lx + c1_r * dr1_ly),
                    ],
                    dtype=np.float64,
                )
                qp_retry = self.qp.solve(
                    stance_foot,
                    ps,
                    psis,
                    xi_td_cop,
                    qp_refs,
                    obstacles=self._obstacles,
                    t_now=t_now,
                    phi=phi_c,
                    locked_step1=locked_step1,
                    v_swing_max=self.v_swing_max,
                    p_swing_cur=p_sw_cur,
                )
                if qp_retry.feasible and not qp_retry.used_capture_stop:
                    qp_res = qp_retry
            planned_steps = [s.copy() for s in qp_res.steps]
            qp_feasible = qp_res.feasible
            used_capture_stop = qp_res.used_capture_stop
            xi_traj_out = qp_res.xi_traj

        # Mark stop_flag_2 accurately: ONLY set is_stop on step 1/2 if steps 1 & 2 actually reach terminal stance
        # (or if emergency 2-step capture-stop was triggered).
        if not used_capture_stop and closing_snap_steps is None and len(planned_steps) >= 2:
            s1, s2 = planned_steps[0], planned_steps[1]
            cand_L = (s1.pos, s1.yaw) if s1.foot == FOOT_LEFT else (s2.pos, s2.yaw)
            cand_R = (s1.pos, s1.yaw) if s1.foot == FOOT_RIGHT else (s2.pos, s2.yaw)
            pair_reaches_goal = (
                math.hypot(float(cand_L[0][0] - goal_L[0][0]), float(cand_L[0][1] - goal_L[0][1])) <= 0.045
                and math.hypot(float(cand_R[0][0] - goal_R[0][0]), float(cand_R[0][1] - goal_R[0][1])) <= 0.045
                and abs(float(wrap_to_pi_np(cand_L[1] - goal_L[1]))) <= 0.08
                and abs(float(wrap_to_pi_np(cand_R[1] - goal_R[1]))) <= 0.08
            )
            planned_steps[0].is_stop = False
            planned_steps[1].is_stop = bool(pair_reaches_goal)

        # 5. Hardware-level MidSwingTargetLock on u_1 (phi <= 0.65 box, phi > 0.70 strict freeze)
        locked_s1, is_frozen = self.target_lock.update_world(
            req_mode,
            ps,
            psis,
            planned_steps[0],
            phi_c,
            p_swing_world=p_swing_est,
            swing_start_world=psw if phi_c <= 0.05 else None,
            step_id=step_id,
        )
        planned_steps[0] = locked_s1
        t_rem = (1.0 - phi_c) * locked_s1.step_duration

        stance_target = FootstepTarget(foot=stance_foot, pos=ps, yaw=psis, step_duration=0.0, ds_duration=0.05)
        plan = FootstepPlan(
            mode=req_mode,
            stance_foot=stance_target,
            steps=planned_steps,
            phi=phi_c,
            t_rem=t_rem,
            xi_0=xi.copy(),
            xi_traj=xi_traj_out,
            qp_feasible=qp_feasible,
            used_capture_stop=used_capture_stop,
            mid_swing_frozen=is_frozen,
            anchor_source=anchor_source,
        )
        plan.g_step = plan.to_g_step(ps, psis, ds_canonical_u2=ds_canonical_u2)
        plan.solve_time_ms = (time.perf_counter() - t0_wall) * 1e3
        return plan
