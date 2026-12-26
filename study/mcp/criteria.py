"""The lambda-family of moment criteria (Theorem 2).

For a statistic Lambda = K . phi with sigma_j^2 = K' C^(j) K and gap D = K'Y, the
criterion indexed by r is

    V_r(K) = (sigma_m^r + sigma_n^r)^{2/r} / (K'Y)^2 ,

that is, the squared l_r norm of the pair (sigma_m, sigma_n) per unit gap. Its
stationary points are exactly the moment-computable directions K = F_lambda^{-1} Y at

    lambda = sigma_n^{2-r} / (sigma_m^{2-r} + sigma_n^{2-r}) ,

so r = 2 gives Kunchenko's deflection (lambda = 1/2), r = 1 the asymptotic-normality
criterion (Yu), r = 2/3 the Chebyshev/Cantelli criterion (PE). In the power-family
parametrisation of the spec, p = 2 - r.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .projection import ClassMoments, solve_lambda

R_KU1, R_YU, R_PE = 2.0, 1.0, 2.0 / 3.0
NAMES = {"KU1": R_KU1, "YU": R_YU, "PE": R_PE}


def sigmas(K: np.ndarray, cm: ClassMoments, cn: ClassMoments) -> tuple[float, float]:
    return float(np.sqrt(max(K @ cm.C @ K, 0.0))), float(np.sqrt(max(K @ cn.C @ K, 0.0)))


def criterion(K: np.ndarray, cm: ClassMoments, cn: ClassMoments, r: float) -> float:
    """V_r(K); smaller is better. Scale-invariant in K."""
    sm, sn = sigmas(K, cm, cn)
    gap = float(K @ (cn.mu - cm.mu))
    if gap == 0.0:
        return float("inf")
    return float((sm ** r + sn ** r) ** (2.0 / r) / gap ** 2)


def lambda_of(sm: float, sn: float, r: float) -> float:
    """Fixed-point map lambda = sigma_n^{2-r} / (sigma_m^{2-r} + sigma_n^{2-r})."""
    p = 2.0 - r
    if p == 0.0:
        return 0.5
    a, b = sm ** p, sn ** p
    return float(b / (a + b))


@dataclass
class FixedPoint:
    r: float
    lam: float
    K: np.ndarray
    sigma_m: float
    sigma_n: float
    value: float
    iterations: int
    residual: float


def fixed_point(cm: ClassMoments, cn: ClassMoments, r: float, tol: float = 1e-14,
                maxiter: int = 500, lam0: float = 0.5) -> FixedPoint:
    """Iterate lambda <- lambda_of(sigma(K_lambda)) from the deflection point."""
    lam = float(lam0)
    for it in range(1, maxiter + 1):
        sol = solve_lambda(cm, cn, lam)
        sm, sn = sigmas(sol.K, cm, cn)
        new = lambda_of(sm, sn, r)
        res = abs(new - lam)
        lam = new
        if res < tol:
            break
    sol = solve_lambda(cm, cn, lam)
    sm, sn = sigmas(sol.K, cm, cn)
    return FixedPoint(r, lam, sol.K, sm, sn, criterion(sol.K, cm, cn, r), it, res)


def direct_minimum(cm: ClassMoments, cn: ClassMoments, r: float, n_starts: int = 8,
                   seed: int = 20260821) -> tuple[np.ndarray, float]:
    """Minimise V_r directly on the affine slice K'Y = 1 (multistart; V_r is convex
    only for r >= 1, so the PE member needs the restarts)."""
    Y = cn.mu - cm.mu
    s = Y.size
    rng = np.random.default_rng(seed)
    K0 = solve_lambda(cm, cn, 0.5).K
    starts = [K0 / (K0 @ Y)] + [None] * (n_starts - 1)

    def project(K):
        return K / (K @ Y)

    def obj(z):
        K = project(z) if abs(z @ Y) > 1e-300 else z
        return criterion(K, cm, cn, r)

    best, best_val = None, np.inf
    for i in range(n_starts):
        z0 = starts[0] if i == 0 else project(K0 + 0.5 * np.linalg.norm(K0) * rng.standard_normal(s))
        res = minimize(obj, z0, method="Nelder-Mead",
                       options={"xatol": 1e-13, "fatol": 1e-15, "maxiter": 20000, "maxfev": 20000})
        res = minimize(obj, res.x, method="Powell",
                       options={"xtol": 1e-14, "ftol": 1e-16, "maxiter": 20000})
        if res.fun < best_val:
            best, best_val = project(res.x), float(res.fun)
    return best, best_val


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
