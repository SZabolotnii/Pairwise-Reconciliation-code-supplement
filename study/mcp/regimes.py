"""Sum-of-N regime: thresholds, the Gaussian reading of P_e, and the Cantelli barrier.

Lambda_N = sum_{i<=N} K.(phi(x_i) - c); under H_j it has mean N m_j and variance N sigma_j^2.
With the gap D = K'Y split as t_m + t_n = D, the two conditional errors are
Phi(-sqrt(N) t_m/sigma_m) and Phi(-sqrt(N) t_n/sigma_n) in the Gaussian reading, and
sigma^2/(sigma^2 + N t^2) in the exact one-sided Chebyshev (Cantelli) reading.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from .criteria import sigmas
from .projection import ClassMoments


def equalized_split(sigma_m: float, sigma_n: float, gap: float) -> tuple[float, float]:
    """Split that equalises the standardised distances (maximises the error exponent)."""
    t_m = gap * sigma_m / (sigma_m + sigma_n)
    return float(t_m), float(gap - t_m)


def chebyshev_split(sigma_m: float, sigma_n: float, gap: float) -> tuple[float, float]:
    """Split minimising the large-N Cantelli bound: t proportional to sigma^{2/3}."""
    a, b = sigma_m ** (2.0 / 3.0), sigma_n ** (2.0 / 3.0)
    t_m = gap * a / (a + b)
    return float(t_m), float(gap - t_m)


def q_yu(K: np.ndarray, cm: ClassMoments, cn: ClassMoments) -> float:
    """Q = (K'Y)^2/(sigma_m + sigma_n)^2: the exponent parameter of Theorem 5."""
    sm, sn = sigmas(K, cm, cn)
    gap = float(K @ (cn.mu - cm.mu))
    return float(gap ** 2 / (sm + sn) ** 2)


def pe_gaussian(N: int, Q: float) -> float:
    return float(norm.cdf(-np.sqrt(N * Q)))


def pe_gaussian_split(N: int, sigma_m: float, sigma_n: float, t_m: float, t_n: float) -> float:
    return float(0.5 * (norm.cdf(-np.sqrt(N) * t_m / sigma_m) + norm.cdf(-np.sqrt(N) * t_n / sigma_n)))


def best_gaussian_split(N: int, sigma_m: float, sigma_n: float, gap: float) -> tuple[float, float]:
    """Exact minimiser of the Gaussian P_e over the split (equalisation is its N -> inf limit)."""
    f = lambda t: pe_gaussian_split(N, sigma_m, sigma_n, t, gap - t)
    res = minimize_scalar(f, bounds=(1e-9 * gap, gap * (1 - 1e-9)), method="bounded",
                          options={"xatol": 1e-14})
    return float(res.x), float(res.fun)


def pe_cantelli_split(N: int, sigma_m: float, sigma_n: float, t_m: float, t_n: float) -> float:
    """Exact one-sided Chebyshev bound on P_e for the given split; valid at every N."""
    return float(0.5 * (sigma_m ** 2 / (sigma_m ** 2 + N * t_m ** 2)
                        + sigma_n ** 2 / (sigma_n ** 2 + N * t_n ** 2)))


def best_cantelli_split(N: int, sigma_m: float, sigma_n: float, gap: float) -> tuple[float, float]:
    f = lambda t: pe_cantelli_split(N, sigma_m, sigma_n, t, gap - t)
    res = minimize_scalar(f, bounds=(1e-9 * gap, gap * (1 - 1e-9)), method="bounded",
                          options={"xatol": 1e-14})
    return float(res.x), float(res.fun)


def mc_error(law_m, law_n, cols, K: np.ndarray, mu_m_feat: np.ndarray, t_m: float,
             N: int, n_blocks: int, rng: np.random.Generator, chunk: int = 20_000) -> tuple[float, float]:
    """Monte-Carlo P_e of the rule "decide H_n iff Lambda_N > N (K.mu^m + t_m)".

    Returns (P_e, MC standard error); the resampling unit is one block of N draws.
    Blocks are drawn in chunks so that memory stays flat in N.
    """
    from .basis import features

    tau = float(K @ mu_m_feat + t_m)
    wrong = 0
    total = 0
    for law, bad in ((law_m, lambda s: s > 0.0), (law_n, lambda s: s <= 0.0)):
        done = 0
        while done < n_blocks:
            b = min(chunk, n_blocks - done)
            x = law.rvs(b * N, rng).reshape(b, N)
            lam = features(cols, x) @ K - tau
            wrong += int(bad(lam.sum(axis=1) / N).sum())
            done += b
            total += b
    p = wrong / total
    return float(p), float(np.sqrt(max(p * (1 - p), 0.0) / total))


def mc_errors_multi(law_m, law_n, cols, rules: list[tuple[np.ndarray, float]], N: int,
                    n_blocks: int, rng: np.random.Generator, chunk: int = 20_000) -> np.ndarray:
    """P_e of several statistics (K, tau) evaluated on the *same* blocks.

    Pairing the rules on one draw is what makes the lambda comparison of C15 a paired
    experiment; the resampling unit is the block of N observations.
    """
    from .basis import features

    wrong = np.zeros(len(rules))
    total = 0
    for law, sign in ((law_m, +1.0), (law_n, -1.0)):
        done = 0
        while done < n_blocks:
            b = min(chunk, n_blocks - done)
            f = features(cols, law.rvs(b * N, rng).reshape(b, N))
            for i, (K, tau) in enumerate(rules):
                s = (f @ K).mean(axis=1) - tau
                wrong[i] += float(np.sum(s > 0.0) if sign > 0 else np.sum(s <= 0.0))
            done += b
            total += b
    return wrong / total
