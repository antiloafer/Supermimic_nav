"""Optional SLSQP confirmation for degenerate legacy QPs on hosts with SciPy."""

import numpy as np


def confirm_reduced_qp(H_r, g_r, A_r, b_r):
    try:
        from scipy.optimize import minimize
    except ImportError:
        return None

    def _obj(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        hx = H_r @ x_vec
        return 0.5 * float(np.dot(x_vec, hx)) + float(np.dot(g_r, x_vec)), hx + g_r

    cons = [{"type": "ineq", "fun": lambda x_vec: b_r - A_r @ x_vec, "jac": lambda _: -A_r}]

    res = minimize(
        _obj,
        np.zeros_like(g_r, dtype=np.float64),
        method="SLSQP",
        jac=True,
        constraints=cons,
        options={"maxiter": 60, "ftol": 1e-8},
    )
    return np.asarray(res.x, dtype=np.float64)
