"""Independent first-order optimality check for a Rust solve (drop-in metric, roadmap §6).

Independent of the solver *and* of the automatic differentiation: derivatives are central
finite differences of ``CompiledModel.evaluate_objective`` / ``evaluate_constraints``, the active
set is re-derived from the returned point, and the multipliers are re-estimated by a
sign-constrained linear least-squares fit (``scipy.optimize.lsq_linear``). The solver's own
multipliers and KKT residuals are not used.

Problem form: minimize f(x) subject to lo_r <= c_r(x) <= hi_r and xl <= x <= xu.
Stationarity: grad f + sum_r lambda_r grad c_r + sum_i mu_i e_i = 0 with
lambda_r >= 0 for an active upper side, <= 0 for an active lower side, free for equalities,
0 for inactive rows (same signs for the bound multipliers mu_i).

Integer variables (ADR-0017) must be whole numbers and are then held fixed: the point is checked
as a KKT point of the continuous problem with the integers at their values.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

FEAS_TOL = 1e-5  # relative to 1 + |bound|
ACTIVE_TOL = 1e-4  # relative to 1 + |bound|
STAT_TOL = 1e-4  # relative to 1 + ||grad f||_inf + max row norm


def _fd_grad(fun, x, h_rel=1e-6):
    x = np.asarray(x, float)
    out = []
    for i in range(len(x)):
        h = h_rel * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        out.append((np.asarray(fun(xp)) - np.asarray(fun(xm))) / (2 * h))
    return np.array(out)  # shape (n,) or (n, m)


def check(compiled, x, p=None) -> dict:
    """Return ``{"feasible", "stationary", "primal", "stationarity"}`` for point ``x``."""
    p = list(compiled.parameter_values) if p is None else list(p)
    x = np.asarray(x, float)
    n = len(x)
    xb = np.array(compiled.variable_bounds, float).reshape(n, 2)
    ints = list(getattr(compiled, "integer_variables", []) or [])
    integral = all(abs(x[i] - round(x[i])) <= 1e-9 for i in ints)
    for i in ints:
        if xb[i, 0] <= x[i] <= xb[i, 1]:
            xb[i] = (x[i], x[i])
    cb = np.array(compiled.constraint_bounds, float).reshape(-1, 2)
    m = len(cb)
    c = np.asarray(compiled.evaluate_constraints(list(x), p), float)

    def viol(v, lo, hi):
        return max(
            0.0,
            (lo - v) / (1 + abs(lo)) if np.isfinite(lo) else 0.0,
            (v - hi) / (1 + abs(hi)) if np.isfinite(hi) else 0.0,
        )

    primal = max(
        [viol(c[r], *cb[r]) for r in range(m)] + [viol(x[i], *xb[i]) for i in range(n)] + [0.0]
    )

    g = _fd_grad(lambda z: compiled.evaluate_objective(list(z), p), x)
    cols, lo_b, hi_b = [], [], []
    if m:
        J = _fd_grad(lambda z: compiled.evaluate_constraints(list(z), p), x).reshape(n, m).T
        for r in range(m):
            lo, hi = cb[r]
            if lo == hi:
                cols.append(J[r])
                lo_b.append(-np.inf)
                hi_b.append(np.inf)
                continue
            if np.isfinite(hi) and c[r] >= hi - ACTIVE_TOL * (1 + abs(hi)):
                cols.append(J[r])
                lo_b.append(0.0)
                hi_b.append(np.inf)
            if np.isfinite(lo) and c[r] <= lo + ACTIVE_TOL * (1 + abs(lo)):
                cols.append(J[r])
                lo_b.append(-np.inf)
                hi_b.append(0.0)
        row_scale = np.abs(J).max(initial=0.0)
    else:
        row_scale = 0.0
    for i in range(n):
        lo, hi = xb[i]
        e = np.zeros(n)
        e[i] = 1.0
        if lo == hi:
            cols.append(e)
            lo_b.append(-np.inf)
            hi_b.append(np.inf)
            continue
        if np.isfinite(hi) and x[i] >= hi - ACTIVE_TOL * (1 + abs(hi)):
            cols.append(e)
            lo_b.append(0.0)
            hi_b.append(np.inf)
        if np.isfinite(lo) and x[i] <= lo + ACTIVE_TOL * (1 + abs(lo)):
            cols.append(e)
            lo_b.append(-np.inf)
            hi_b.append(0.0)
    if cols:
        A = np.array(cols).T
        sol = lsq_linear(A, -g, bounds=(lo_b, hi_b), lsmr_tol="auto", max_iter=5000)
        res = g + A @ sol.x
    else:
        res = g
    scale = 1.0 + np.abs(g).max(initial=0.0) + row_scale
    stationarity = float(np.abs(res).max(initial=0.0) / scale)
    return {
        "feasible": bool(primal <= FEAS_TOL and integral),
        "stationary": bool(stationarity <= STAT_TOL),
        "primal": float(primal),
        "stationarity": stationarity,
    }
