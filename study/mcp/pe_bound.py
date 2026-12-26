"""PE thresholds and candidate-set exclusion (paper C1, Theorem 5).

Under H_m a candidate is excluded if any Lambda_mn >= theta_mn. Exact
population means/variances give a union-bound coverage guarantee. Plug-in
moments require separate validation. Several candidates may survive; this
event is not the error of a forced single-label classifier. The legacy Lean
PE_error_bound additionally assumes an aggregator property (`hchoose`).
"""
from __future__ import annotations

import numpy as np


def pe_threshold(mean: float, var: float, eps: float) -> float:
    if not np.isfinite([mean, var, eps]).all() or var <= 0 or eps <= 0:
        raise ValueError("PE requires finite moments and positive variance and budget")
    return float(mean + np.sqrt(var / eps))


def duel_stats(pw: dict, m: int, n: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(K_signed, c, mean_m, var_m) of the duel statistic oriented in favour of n under H_m."""
    if m < n:
        d = pw[(m, n)]
        return d["K"], d["c"], -0.5 * d["J"], d["var_i"]
    d = pw[(n, m)]
    return -d["K"], d["c"], -0.5 * d["J"], d["var_j"]


def any_duel_lost(Phi: np.ndarray, pw: dict, m: int, eps_per_duel: float) -> np.ndarray:
    """Return exclusion of candidate m, not forced-classifier error."""
    M = 1 + max(max(k) for k in pw)
    lost = np.zeros(Phi.shape[0], dtype=bool)
    for n in range(M):
        if n == m:
            continue
        K, c, mean_m, var_m = duel_stats(pw, m, n)
        lam = (Phi - c) @ K
        lost |= lam >= pe_threshold(mean_m, var_m, eps_per_duel)
    return lost


def pe_acceptance_mask(Phi: np.ndarray, pw: dict, eps_per_duel: float) -> np.ndarray:
    """Return membership in Gamma as an (observations, classes) boolean array.

Rows may contain zero, one or several candidates. No tie-breaking is applied.
For a total per-class budget eps, supply eps_per_duel=eps/(M-1).
"""
    M = 1 + max(max(k) for k in pw)
    return np.column_stack([
        ~any_duel_lost(Phi, pw, m, eps_per_duel) for m in range(M)
    ])
