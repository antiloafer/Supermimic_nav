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
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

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
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_UPPER_BODY_RADIUS,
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
        w = -np.linalg.solve(H_r, g_r)
    except np.linalg.LinAlgError:
        return z_p, False

    if m_ineq == 0:
        return z_p + Z @ w, True

    active: list[int] = []
    u_mult = np.zeros(0, dtype=np.float64)
    gi_failed = False

    for _ in range(max_iter):
        slacks = b_r - A_r @ w
        # Mask already-active constraints so rounding doesn't re-pick them
        for idx_a in active:
            slacks[idx_a] = 0.0
        q = int(np.argmin(slacks))
        if slacks[q] >= -tol:
            z_sol = z_p + Z @ w
            return z_sol, True

        n_plus = A_r[q]
        u_plus = 0.0

        inner_guard = 0
        while inner_guard < max_iter:
            inner_guard += 1
            k_act = len(active)
            if k_act == 0:
                dw = -np.linalg.solve(H_r, n_plus)
                du = np.zeros(0, dtype=np.float64)
            else:
                N_act = A_r[active].T  # (r_dim, k_act)
                kkt = np.zeros((r_dim + k_act, r_dim + k_act), dtype=np.float64)
                kkt[:r_dim, :r_dim] = H_r
                kkt[:r_dim, r_dim:] = N_act
                kkt[r_dim:, :r_dim] = N_act.T
                # Tiny dual regularization only if rank-deficient
                rhs = np.zeros(r_dim + k_act, dtype=np.float64)
                rhs[:r_dim] = -n_plus
                try:
                    sol = np.linalg.solve(kkt, rhs)
                except np.linalg.LinAlgError:
                    gi_failed = True
                    break
                dw = sol[:r_dim]
                du = sol[r_dim:]

            dw_norm = float(np.linalg.norm(dw))
            # Dual blocking step length
            t1 = float("inf")
            drop_pos = -1
            for j in range(k_act):
                if du[j] < -1e-12:
                    cand_t = -u_mult[j] / du[j]
                    if cand_t < t1:
                        t1 = cand_t
                        drop_pos = j

            if dw_norm <= 1e-11:
                if drop_pos < 0 or not math.isfinite(t1):
                    # Exact Farkas certificate of primal infeasibility (du >= 0, N_act @ du = -n_plus)
                    return z_p, False
                u_mult = u_mult + t1 * du
                u_plus += t1
                active.pop(drop_pos)
                u_mult = np.delete(u_mult, drop_pos)
                continue

            denom = float(np.dot(n_plus, dw))
            if denom >= -1e-13:
                gi_failed = True
                break
            t2 = (b_r[q] - float(np.dot(n_plus, w))) / denom
            t_step = min(t1, t2)
            if not math.isfinite(t_step) or t_step < -1e-9:
                gi_failed = True
                break
            t_step = max(0.0, t_step)

            w = w + t_step * dw
            if k_act > 0:
                u_mult = u_mult + t_step * du
            u_plus += t_step

            if t2 <= t1 + 1e-12:
                active.append(q)
                u_mult = np.append(u_mult, u_plus)
                break
            else:
                active.pop(drop_pos)
                u_mult = np.delete(u_mult, drop_pos)

        if gi_failed:
            break
    else:
        gi_failed = True

    # Fallback / infeasibility confirmation via SciPy SLSQP on reduced space
    def _obj(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        hx = H_r @ x_vec
        return 0.5 * float(np.dot(x_vec, hx)) + float(np.dot(g_r, x_vec)), hx + g_r

    cons = [{"type": "ineq", "fun": lambda x_vec: b_r - A_r @ x_vec, "jac": lambda _: -A_r}]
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
    v_swing_max: float = 1.80,
    p_swing_cur: np.ndarray | None = None,
    omega_0: float = G1_OMEGA_0,
) -> tuple[list[FootstepTarget], np.ndarray]:
    """Compute collision-free 2-step emergency capture-stop ``(u_1 = proj_free(xi_0), u_2 = DS-stop)``."""
    f0 = parse_foot(stance_foot)
    ps = np.asarray(p_stance, dtype=np.float64)
    ground_z = float(ps[2]) if ps.size >= 3 else 0.0
    psis = float(wrap_to_pi_np(psi_stance))
    xi = np.asarray(xi_0, dtype=np.float64)[:2].copy()
    obs_list = obstacles or []

    f1 = 1 - f0
    t1_dur = 0.32  # fast emergency capture swing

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
                r_safe = obs.radius_at(t_td1) + max(G1_FOOT_COLLISION_RADIUS, 0.20 if obs.height > 0.20 else 0.12)
                diff = p1_xy - c
                dist = float(math.hypot(float(diff[0]), float(diff[1])))
                if dist < r_safe:
                    if dist > 1e-6:
                        p1_xy = c + (r_safe / dist) * diff
                    else:
                        lat_dir = 1.0 if f1 == FOOT_LEFT else -1.0
                        p1_xy = c + r_safe * np.array([-math.sin(psis) * lat_dir, math.cos(psis) * lat_dir])

            # 2. Clamp into G1 kinematic reach & strict anti-crossover wrt stance foot
            dp1, _ = world_to_local_pose_np(np.array([p1_xy[0], p1_xy[1], 0.0]), psi1, ps, psis)
            dx1 = float(np.clip(dp1[0], -0.22, 0.42))
            if f1 == FOOT_LEFT:
                dy1 = float(np.clip(dp1[1], G1_MIN_ANTI_CROSSOVER_Y + 0.015, 0.38))
            else:
                dy1 = float(np.clip(dp1[1], -0.38, -(G1_MIN_ANTI_CROSSOVER_Y + 0.015)))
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

    b1 = math.exp(omega_0 * t1_dur)
    xi_1 = p1_xy + b1 * (xi - p1_xy)

    # Step 2 (DS-stop companion foot beside p1, or capturing xi_1 if step 1 was frozen)
    f2 = f0
    lat2 = G1_NOMINAL_STANCE_WIDTH if f2 == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
    if locked_step1 is not None and phi > 0.65:
        p2_cand_xy = xi_1.copy()
    else:
        p2_w_nom, _ = local_to_world_pose_np(
            np.array([0.0, lat2, 0.0]),
            0.0,
            np.array([p1_xy[0], p1_xy[1], ground_z]),
            psi1,
        )
        p2_cand_xy = p2_w_nom[:2].copy()

    t2_dur = 0.36
    t_td2 = t_now + (1.0 - float(np.clip(phi, 0.0, 1.0))) * t1_dur + 0.05 + t2_dur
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
        dx2 = float(np.clip(dp2[0], -0.22, 0.42))
        if f2 == FOOT_LEFT:
            dy2 = float(np.clip(dp2[1], G1_MIN_ANTI_CROSSOVER_Y + 0.015, 0.38))
        else:
            dy2 = float(np.clip(dp2[1], -0.38, -(G1_MIN_ANTI_CROSSOVER_Y + 0.015)))
        p2_w, _ = local_to_world_pose_np(
            np.array([dx2, dy2, 0.0]),
            0.0,
            np.array([p1_xy[0], p1_xy[1], ground_z]),
            psi1,
        )
        p2_cand_xy = p2_w[:2].copy()

    b2 = math.exp(omega_0 * t2_dur)
    xi_2 = p2_cand_xy + b2 * (xi_1 - p2_cand_xy)

    step1 = FootstepTarget(
        foot=f1,
        pos=np.array([p1_xy[0], p1_xy[1], ground_z], dtype=np.float64),
        yaw=psi1,
        step_duration=t1_dur,
        ds_duration=0.05,
        is_stop=False,
        t_start=t_now,
        t_end=t_now + t1_dur + 0.05,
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
    xi_traj = np.vstack([xi, xi_1, xi_2])
    return [step1, step2], xi_traj


# ---------------------------------------------------------------------------
# 20-50 Hz 4-Step DCM-Footstep Convex QP with Linearized Discrete-Time CBFs
# ---------------------------------------------------------------------------


@dataclass
class DCMQPResult:
    """Solution of the 4-Step DCM-Footstep Convex QP."""

    steps: list[FootstepTarget]
    xi_traj: np.ndarray  # (N+1, 2) exact recursion xi_k = p_k + exp(omega_0 * T_k) * (xi_{k-1} - p_k)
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

        # Inscribed 8-gon normals for linear L2 disk approximation ||dp||_2 <= r_max
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        self._oct_normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def compute_dcm_trajectory(
        self,
        xi_0: np.ndarray,
        p_steps_xy: np.ndarray,
        durations: np.ndarray,
    ) -> np.ndarray:
        """Evaluate exact recursion ``xi_k = p_k + exp(omega_0 * T_k) * (xi_{k-1} - p_k)``."""
        n = p_steps_xy.shape[0]
        traj = np.zeros((n + 1, 2), dtype=np.float64)
        traj[0] = np.asarray(xi_0, dtype=np.float64)[:2]
        for k in range(n):
            b_k = math.exp(self.omega_0 * float(durations[k]))
            pk = p_steps_xy[k]
            traj[k + 1] = pk + b_k * (traj[k] - pk)
        return traj

    def _build_dcm_matrices(
        self,
        xi_0: np.ndarray,
        durations: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build exact affine maps ``xi_k(z) = M_k @ z + d_k`` for ``k = 0..N``."""
        n = len(durations)
        dim = 2 * n
        M_list = [np.zeros((2, dim), dtype=np.float64)]
        d_list = [np.asarray(xi_0, dtype=np.float64)[:2].copy()]
        for k in range(1, n + 1):
            b_k = math.exp(self.omega_0 * float(durations[k - 1]))
            E_k = np.zeros((2, dim), dtype=np.float64)
            E_k[0, 2 * (k - 1)] = 1.0
            E_k[1, 2 * (k - 1) + 1] = 1.0
            M_k = (1.0 - b_k) * E_k + b_k * M_list[k - 1]
            d_k = b_k * d_list[k - 1]
            M_list.append(M_k)
            d_list.append(d_k)
        return M_list, d_list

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
        t_landings: np.ndarray,
        obstacles: list[DynamicObstacleTube],
        *,
        phi: float,
        locked_p1_xy: np.ndarray | None,
        v_swing_max: float,
        p_swing_xy: np.ndarray | None,
        exact_midpoint_capture: bool,
    ) -> tuple[np.ndarray, bool]:
        n = len(feet)
        dim = 2 * n
        M_list, d_list = self._build_dcm_matrices(xi_0, durations)

        H = np.zeros((dim, dim), dtype=np.float64)
        g = np.zeros(dim, dtype=np.float64)

        # 1. Reference foothold tracking + relative step smoothness + DCM centering
        for k in range(n):
            idx = slice(2 * k, 2 * k + 2)
            w_r = self.w_terminal if k >= n - 2 else self.w_ref
            H[idx, idx] += w_r * np.eye(2)
            g[idx] -= w_r * ref_xy[k]

            # Step displacement regularization (p_k - p_{k-1}) ~ (ref_k - ref_{k-1})
            E_diff = np.zeros((2, dim), dtype=np.float64)
            E_diff[:, idx] = np.eye(2)
            if k == 0:
                d_ref = ref_xy[0] - p0_xy
                const_prev = -p0_xy
            else:
                E_diff[:, 2 * (k - 1) : 2 * k] = -np.eye(2)
                d_ref = ref_xy[k] - ref_xy[k - 1]
                const_prev = np.zeros(2, dtype=np.float64)
            rhs_diff = d_ref - const_prev
            H += self.w_rel_step * (E_diff.T @ E_diff)
            g -= self.w_rel_step * (E_diff.T @ rhs_diff)

            # Intermediate DCM proximity ||xi_{k+1} - p_{k+1}||^2 for k = 0..n-2
            if k < n - 1:
                E_k = np.zeros((2, dim), dtype=np.float64)
                E_k[:, idx] = np.eye(2)
                J_dcm = M_list[k + 1] - E_k
                H += self.w_dcm_step * (J_dcm.T @ J_dcm)
                g += self.w_dcm_step * (J_dcm.T @ d_list[k + 1])

        # Terminal capture centering ||xi_N - 0.5*(p_{N-1} + p_N)||^2
        E_mid_N = np.zeros((2, dim), dtype=np.float64)
        E_mid_N[:, 2 * (n - 2) : 2 * (n - 1)] = 0.5 * np.eye(2)
        E_mid_N[:, 2 * (n - 1) : 2 * n] = 0.5 * np.eye(2)
        J_cap = M_list[n] - E_mid_N
        H += self.w_terminal_capture * (J_cap.T @ J_cap)
        g += self.w_terminal_capture * (J_cap.T @ d_list[n])

        # 2. Linear Equality Constraints C z = d
        C_rows: list[np.ndarray] = []
        d_vals: list[float] = []

        if locked_p1_xy is not None and phi > 0.65:
            for j in range(2):
                row = np.zeros(dim, dtype=np.float64)
                row[j] = 1.0
                C_rows.append(row)
                d_vals.append(float(locked_p1_xy[j]))

        if exact_midpoint_capture:
            # Exact segment midpoint capture: xi_N == 0.5 * (p_{N-1} + p_N) in Conv(p_{N-1}, p_N)
            for j in range(2):
                C_rows.append(J_cap[j].copy())
                d_vals.append(-float(d_list[n][j]))

        # 3. Linear Inequality Constraints A z <= b
        A_rows: list[np.ndarray] = []
        b_vals: list[float] = []

        # 3a. Kinematic reachability & strict anti-crossover for every step k = 0..n-1
        for k in range(n):
            if k == 0 and locked_p1_xy is not None and phi > 0.65:
                continue
            psi_prev = psi0 if k == 0 else float(yaws[k - 1])
            R_prev_T = rot2d_np(-psi_prev)  # rows are local +X and +Y axes of foot k-1
            E_rel = np.zeros((2, dim), dtype=np.float64)
            E_rel[:, 2 * k : 2 * k + 2] = R_prev_T
            if k == 0:
                offset = R_prev_T @ p0_xy
            else:
                E_rel[:, 2 * (k - 1) : 2 * k] = -R_prev_T
                offset = np.zeros(2, dtype=np.float64)

            # Longitudinal bounds: -0.22 <= dx <= 0.42
            A_rows.append(E_rel[0].copy())
            b_vals.append(0.42 + float(offset[0]))
            A_rows.append(-E_rel[0].copy())
            b_vals.append(0.22 - float(offset[0]))

            # Lateral strict anti-crossover: y_L_in_R >= 0.145 (> 0.14), y_R_in_L <= -0.145 (< -0.14)
            y_min = G1_MIN_ANTI_CROSSOVER_Y + 0.005
            y_max = 0.38
            if feet[k] == FOOT_LEFT:
                # y_min <= dy <= y_max
                A_rows.append(E_rel[1].copy())
                b_vals.append(y_max + float(offset[1]))
                A_rows.append(-E_rel[1].copy())
                b_vals.append(-y_min - float(offset[1]))
            else:
                # -y_max <= dy <= -y_min
                A_rows.append(E_rel[1].copy())
                b_vals.append(-y_min + float(offset[1]))
                A_rows.append(-E_rel[1].copy())
                b_vals.append(y_max - float(offset[1]))

            # Also enforce anti-crossover in landing foot heading frame psi_k
            psi_cur = float(yaws[k])
            if abs(float(wrap_to_pi_np(psi_cur - psi_prev))) > 1e-3:
                R_cur_T = rot2d_np(-psi_cur)
                E_rev = np.zeros((2, dim), dtype=np.float64)
                # Stance wrt landing: p_{k-1} - p_k in F_k
                E_rev[:, 2 * k : 2 * k + 2] = -R_cur_T
                if k == 0:
                    off_rev = -R_cur_T @ p0_xy
                else:
                    E_rev[:, 2 * (k - 1) : 2 * k] = R_cur_T
                    off_rev = np.zeros(2, dtype=np.float64)
                if feet[k] == FOOT_LEFT:
                    # Right stance in Left landing frame: dy_rev <= -0.143
                    A_rows.append(E_rev[1].copy())
                    b_vals.append(-(G1_MIN_ANTI_CROSSOVER_Y + 0.003) + float(off_rev[1]))
                else:
                    # Left stance in Right landing frame: -dy_rev <= -0.143
                    A_rows.append(-E_rev[1].copy())
                    b_vals.append(-(G1_MIN_ANTI_CROSSOVER_Y + 0.003) - float(off_rev[1]))

        # 3b. Shrinking mid-swing reachability disk for 0 < phi <= 0.65 (inscribed 8-gon)
        if 0.0 < phi <= 0.65 and p_swing_xy is not None:
            r_max = max(0.01, v_swing_max * (1.0 - phi) * float(durations[0]))
            for m_idx in range(8):
                n_oct = self._oct_normals[m_idx]
                row = np.zeros(dim, dtype=np.float64)
                row[0:2] = n_oct
                A_rows.append(row)
                b_vals.append(r_max + float(np.dot(n_oct, p_swing_xy)))

        # 3c. Relaxed polygon capture Conv(Sole_{N-1}, Sole_N) when Stage B is active
        if not exact_midpoint_capture:
            # Project xi_N - 0.5*(p_{N-1} + p_N) onto pair segment axis & perpendicular axis
            seg = lin_xy[n - 1] - lin_xy[n - 2]
            seg_len = float(math.hypot(float(seg[0]), float(seg[1])))
            if seg_len > 1e-4:
                u_par = seg / seg_len
            else:
                u_par = np.array([-math.sin(yaws[n - 1]), math.cos(yaws[n - 1])], dtype=np.float64)
            u_perp = np.array([-u_par[1], u_par[0]], dtype=np.float64)
            # Inside segment span along u_par (0.48 * seg_len) and G1 sole length margin along u_perp (0.07 m)
            par_bound = max(0.08, 0.48 * seg_len)
            perp_bound = 0.070
            for axis_vec, bound in ((u_par, par_bound), (-u_par, par_bound), (u_perp, perp_bound), (-u_perp, perp_bound)):
                A_rows.append(axis_vec @ J_cap)
                b_vals.append(bound - float(axis_vec @ d_list[n]))

        # 3d. Linearized Discrete-Time CBF (DCBF) Moving-Obstacle Constraints:
        #     * Foot envelope: h_{f,k}(p_k) >= 0 and same-foot DCBF h_{f,k}(p_k) >= (1 - gamma) * h_{f,k-2}(p_{k-2})
        #     * Upper-body 0.32 m cylinder: h_{b,k}(q_k) >= 0 and step-to-step h_{b,k+1} >= (1 - gamma) * h_{b,k}
        one_minus_gamma = 1.0 - self.cbf_gamma
        for obs in obstacles:
            foot_alphas: list[np.ndarray] = []
            foot_betas: list[float] = []
            foot_active: list[bool] = []

            body_alphas: list[np.ndarray] = []
            body_betas: list[float] = []
            body_active: list[bool] = []

            for k in range(n + 1):
                tk = float(t_landings[0] - durations[0]) if k == 0 else float(t_landings[k - 1])
                ck = obs.center_at(tk)
                rf_eff = obs.radius_at(tk) + G1_FOOT_COLLISION_RADIUS + 0.01

                qk_bar = p0_xy if k == 0 else lin_xy[k - 1]
                dk = qk_bar - ck
                rho = float(math.hypot(float(dk[0]), float(dk[1])))
                nk = dk / rho if rho > 1e-6 else np.array([-math.sin(psi0), math.cos(psi0)], dtype=np.float64)

                alpha_f = np.zeros(dim, dtype=np.float64)
                if k == 0:
                    beta_f = float(np.dot(nk, p0_xy - ck)) - rf_eff
                else:
                    alpha_f[2 * (k - 1) : 2 * k] = nk
                    beta_f = -float(np.dot(nk, ck)) - rf_eff
                foot_alphas.append(alpha_f)
                foot_betas.append(beta_f)
                foot_active.append(rho < rf_eff + 1.80)

                if obs.height > 0.20 and k >= 1:
                    rb_eff = obs.radius_at(tk) + G1_UPPER_BODY_RADIUS + 0.005
                    prev_bar = p0_xy if k == 1 else lin_xy[k - 2]
                    qb_bar = 0.5 * (prev_bar + lin_xy[k - 1])
                    db = qb_bar - ck
                    rho_b = float(math.hypot(float(db[0]), float(db[1])))
                    nb = db / rho_b if rho_b > 1e-6 else nk
                    alpha_b = np.zeros(dim, dtype=np.float64)
                    alpha_b[2 * (k - 1) : 2 * k] = 0.5 * nb
                    if k == 1:
                        beta_b = float(np.dot(nb, 0.5 * p0_xy - ck)) - rb_eff
                    else:
                        alpha_b[2 * (k - 2) : 2 * (k - 1)] = 0.5 * nb
                        beta_b = -float(np.dot(nb, ck)) - rb_eff
                    body_alphas.append(alpha_b)
                    body_betas.append(beta_b)
                    body_active.append(rho_b < rb_eff + 1.80)

            for k in range(1, n + 1):
                if k == 1 and locked_p1_xy is not None and phi > 0.65:
                    continue
                if foot_active[k]:
                    # Combine positivity h_k >= 0 and initial DCBF bound at k == 2 into a single non-duplicate row!
                    if k == 2:
                        h0_cap = min(max(0.0, foot_betas[0]), 0.30)
                        A_rows.append(-foot_alphas[2])
                        b_vals.append(foot_betas[2] - one_minus_gamma * h0_cap)
                    else:
                        A_rows.append(-foot_alphas[k])
                        b_vals.append(foot_betas[k])
                    if k >= 3 and foot_active[k - 2]:
                        A_rows.append(one_minus_gamma * foot_alphas[k - 2] - foot_alphas[k])
                        b_vals.append(foot_betas[k] - one_minus_gamma * foot_betas[k - 2])

            if obs.height > 0.20:
                for idx_b in range(len(body_alphas)):
                    step_k = idx_b + 1
                    if step_k == 1 and locked_p1_xy is not None and phi > 0.65:
                        continue
                    if body_active[idx_b]:
                        A_rows.append(-body_alphas[idx_b])
                        b_vals.append(body_betas[idx_b])
                        if idx_b >= 1 and body_active[idx_b - 1]:
                            A_rows.append(one_minus_gamma * body_alphas[idx_b - 1] - body_alphas[idx_b])
                            b_vals.append(body_betas[idx_b] - one_minus_gamma * body_betas[idx_b - 1])

        C_mat = np.vstack(C_rows) if C_rows else None
        d_vec = np.asarray(d_vals, dtype=np.float64) if d_vals else None
        A_mat = np.vstack(A_rows) if A_rows else None
        b_vec = np.asarray(b_vals, dtype=np.float64) if b_vals else None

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
        v_swing_max: float = 1.80,
        p_swing_cur: np.ndarray | None = None,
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
        yaws = np.array([s.yaw for s in work_refs], dtype=np.float64)
        feet = [s.foot for s in work_refs]
        durations = np.array([float(np.clip(s.step_duration, 0.30, 0.55)) for s in work_refs], dtype=np.float64)

        t_landings = np.zeros(n, dtype=np.float64)
        t_acc = float(t_now)
        for k in range(n):
            dt_sw = (1.0 - phi_c) * durations[0] if k == 0 else durations[k]
            t_acc += max(0.02, dt_sw)
            t_landings[k] = t_acc
            t_acc += work_refs[k].ds_duration

        locked_xy = locked_step1.xy.copy() if (locked_step1 is not None and phi_c > 0.65) else None
        sw_xy = np.asarray(p_swing_cur, dtype=np.float64)[:2] if p_swing_cur is not None else None

        lin_xy = ref_xy.copy()
        z_sol = np.zeros(2 * n, dtype=np.float64)
        feasible = False

        # Sequential DCBF re-linearization passes (1 pass without obstacles, sqp_passes with obstacles)
        n_passes = self.sqp_passes if obs_list else 1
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
                    t_landings,
                    obs_list,
                    phi=phi_c,
                    locked_p1_xy=locked_xy,
                    v_swing_max=v_swing_max,
                    p_swing_xy=sw_xy,
                    exact_midpoint_capture=exact_mid,
                )
                if not ok:
                    pass_ok = False
                    break
                z_sol = z_cand
                lin_xy = z_sol.reshape(n, 2).copy()
            if pass_ok:
                feasible = True
                break

        # Verify true nonlinear obstacle clearance on QP output (reject if squeezed through narrow gap)
        if feasible and obs_list:
            pts = z_sol.reshape(n, 2)
            for k in range(n):
                if k == 0 and locked_xy is not None:
                    continue
                tk = float(t_landings[k])
                for obs in obs_list:
                    if obs.signed_distance(pts[k], tk, clearance=G1_FOOT_COLLISION_RADIUS - 0.005) < -1e-3:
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
        xi_traj = self.compute_dcm_trajectory(xi, pts_opt, durations)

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
                    is_stop=bool(ref_s.is_stop or k == n - 1),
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
        v_swing_max: float = 1.80,
        pos_stop_tol: float = 0.025,
        yaw_stop_tol: float = math.radians(2.5),
        dcm_stop_tol: float = 0.08,
        lock_waist: bool = False,
    ) -> None:
        self.astar_period_s = float(max(0.0, astar_period_s))
        self.omega_0 = float(omega_0)
        self.v_swing_max = float(v_swing_max)
        self.pos_stop_tol = float(pos_stop_tol)
        self.yaw_stop_tol = float(yaw_stop_tol)
        self.dcm_stop_tol = float(dcm_stop_tol)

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

    def reset(self) -> None:
        self.anchor.reset()
        self.target_lock.reset()
        self._cached_astar_steps = []
        self._last_astar_time = -1e9
        self._last_stance_foot = None
        self._in_ds_stop = False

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
        eR = float(math.hypot(float(p_right[0] - goal_R[0][0]), float(p_right[1] - goal_R[0][1])))
        aL = abs(float(wrap_to_pi_np(psi_left - goal_L[1])))
        aR = abs(float(wrap_to_pi_np(psi_right - goal_R[1])))
        zmp_margin = dual_foot_zmp_margin(p_left[:2], psi_left, p_right[:2], psi_right, xi_0)
        return (
            eL <= self.pos_stop_tol
            and eR <= self.pos_stop_tol
            and aL <= self.yaw_stop_tol
            and aR <= self.yaw_stop_tol
            and zmp_margin >= -0.01
        )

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

        # 3. Stage 1: 10-20 Hz Anytime Spatiotemporal A*
        need_astar = (
            force_astar
            or not self._cached_astar_steps
            or stance_foot != self._last_stance_foot
            or (t_now - self._last_astar_time) >= self.astar_period_s
            or (self._cached_astar_steps and self._cached_astar_steps[0].foot != (1 - stance_foot))
        )
        if need_astar:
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
            if zmp_td >= -0.02 and obs_ok:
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
        # Predict touchdown DCM xi_td at the end of current stance on ps (with bounded G1 sole CoP pushoff)
        t_cur_step = self._cached_astar_steps[0].step_duration if self._cached_astar_steps else 0.42
        dt_rem_stance = max(0.0, (1.0 - phi_c) * t_cur_step)
        if dt_rem_stance > 1e-3 and self._cached_astar_steps:
            b_rem = math.exp(self.omega_0 * dt_rem_stance)
            bm1_rem = max(b_rem - 1.0, 1e-6)
            xi_nom = ps[:2] + b_rem * (xi - ps[:2])
            target_xy = self._cached_astar_steps[0].xy
            R_s_T = rot2d_np(-psis)
            err_loc = R_s_T @ ((xi_nom - target_xy) / bm1_rem)
            dr_loc = np.array(
                [
                    float(np.clip(err_loc[0], -0.075, 0.075)),
                    float(np.clip(err_loc[1], -0.035, 0.035)),
                ],
                dtype=np.float64,
            )
            dr_w = rot2d_np(psis) @ dr_loc
            xi_td_for_qp = xi_nom - bm1_rem * dr_w
        else:
            xi_td_for_qp = xi.copy()

        if closing_snap_steps is not None:
            planned_steps = closing_snap_steps
            qp_feasible = True
            used_capture_stop = False
            xi_traj_out = np.vstack([xi, xi_td_for_qp])
        else:
            qp_res = self.qp.solve(
                stance_foot,
                ps,
                psis,
                xi_td_for_qp,
                self._cached_astar_steps,
                obstacles=self._obstacles,
                t_now=t_now,
                phi=phi_c,
                locked_step1=locked_step1,
                v_swing_max=self.v_swing_max,
                p_swing_cur=p_sw_cur,
            )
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
