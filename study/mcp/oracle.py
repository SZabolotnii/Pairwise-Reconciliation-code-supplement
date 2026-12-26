"""Oracle quantities computed from known densities by quadrature.

Everything here needs `law.pdf`; the moment-computable side of the theory never
does. These functions exist only to check the moment constructions (C1-C9) and
to supply the ceilings D_lambda, the Bayes error and the posterior energies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import integrate

from .laws import KNOTS, Law, quad_piecewise

Func = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Mixture:
    """Finite mixture sum_k pi_k p_k, used as the weight of an L2 projection."""
    laws: tuple[Law, ...]
    weights: tuple[float, ...]

    def expect(self, f: Func) -> float:
        return float(sum(w * law.expect(f) for w, law in zip(self.weights, self.laws)))

    def pdf(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        return sum(w * law.pdf(x) for w, law in zip(self.weights, self.laws))


@dataclass(frozen=True)
class DensityWeight:
    """A weight integrated as one density, not as a sum of class expectations.

    `Mixture.expect` reduces to lambda E_m f + (1-lambda) E_n f, which is the moment
    decomposition itself and therefore cannot test it. This class integrates
    f(x) w(x) dx in a single quadrature pass, so the Gram it returns is independent
    numerical evidence for E_w[phi phi'] = lambda Gamma_m + (1-lambda) Gamma_n.
    """
    pdf_fn: Callable[[np.ndarray], np.ndarray]
    knots: tuple[float, ...] = tuple(KNOTS)

    def expect(self, f: Func) -> float:
        return quad_piecewise(lambda x: f(x) * self.pdf_fn(x), np.asarray(self.knots, float))

    def pdf(self, x) -> np.ndarray:
        return self.pdf_fn(np.asarray(x, float))


def density_weight(law_m: Law, law_n: Law, lam: float) -> DensityWeight:
    knots = np.unique(np.concatenate([KNOTS, np.asarray(law_m.knots + law_n.knots, float)]))
    return DensityWeight(lambda x: lam * law_m.pdf(x) + (1.0 - lam) * law_n.pdf(x),
                         tuple(float(k) for k in knots))


def w_lambda(law_m: Law, law_n: Law, lam: float) -> Mixture:
    """Weight of Theorem 1: w_lambda = lambda p_m + (1 - lambda) p_n."""
    return Mixture((law_m, law_n), (float(lam), 1.0 - float(lam)))


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def t_lambda(law_m: Law, law_n: Law, lam: float) -> Func:
    """Target of Theorem 1: T_lambda = (p_n - p_m) / w_lambda, monotone in the LLR."""
    def T(x):
        x = np.asarray(x, float)
        pm, pn = law_m.pdf(x), law_n.pdf(x)
        return _safe_ratio(pn - pm, lam * pm + (1.0 - lam) * pn)
    return T


def posterior(laws: Sequence[Law], priors: Sequence[float], m: int) -> Func:
    """r_m = pi_m p_m / sum_k pi_k p_k."""
    def r(x):
        x = np.asarray(x, float)
        p = np.stack([law.pdf(x) for law in laws])
        return _safe_ratio(priors[m] * p[m], np.tensordot(np.asarray(priors, float), p, axes=1))
    return r


def llr(law_m: Law, law_n: Law) -> Func:
    def L(x):
        x = np.asarray(x, float)
        pm, pn = law_m.pdf(x), law_n.pdf(x)
        return np.where((pm > 0) & (pn > 0), np.log(np.where(pn > 0, pn, 1.0)) - np.log(np.where(pm > 0, pm, 1.0)), 0.0)
    return L


# ----------------------------------------------------------------- ceilings
def d_lambda(law_m: Law, law_n: Law, lam: float, radius: float | None = None) -> float:
    """D_lambda = int (p_n - p_m)^2 / w_lambda.

    For lambda in (0,1) this is bounded by 1/(lambda(1-lambda)); at the endpoints it is a
    chi-square divergence and may be infinite, in which case the quadrature silently
    truncates where both densities underflow -- use `d_lambda_truncation_scan` to detect it.
    """
    T = t_lambda(law_m, law_n, lam)
    w = w_lambda(law_m, law_n, lam)
    g = lambda x: T(x) ** 2 * w.pdf(x)
    if radius is None:
        return quad_piecewise(g)
    knots = np.concatenate([[-radius], KNOTS[(KNOTS > -radius) & (KNOTS < radius)], [radius]])
    return quad_piecewise(g, knots)


def d_lambda_truncation_scan(law_m: Law, law_n: Law, lam: float,
                             radii=(6.0, 8.0, 10.0, 12.0, 16.0)) -> list[float]:
    """D_lambda restricted to [-R, R] for growing R: a stable sequence means the integral
    converges, a growing one means the chi-square at this lambda diverges."""
    return [d_lambda(law_m, law_n, lam, radius=R) for R in radii]


def ceiling_j(D: float, lam: float) -> float:
    """J_lambda <= D / (1 - lambda(1-lambda) D); infinite once the denominator vanishes."""
    denom = 1.0 - lam * (1.0 - lam) * D
    return float("inf") if denom <= 0 else float(D / denom)


def bayes_error(laws: Sequence[Law], priors: Sequence[float]) -> float:
    """1 - int max_m pi_m p_m: the risk of the MAP rule with known densities."""
    pri = np.asarray(priors, float)

    def g(x):
        x = np.asarray(x, float)
        p = np.stack([law.pdf(x) for law in laws])
        return np.max(pri[:, None] * p, axis=0)

    return float(1.0 - quad_piecewise(g))


def posterior_energy(laws: Sequence[Law], priors: Sequence[float]) -> float:
    """sum_m ||r_m||^2_w = int sum_m pi_m^2 p_m^2 / w: the ceiling of J_M (P6)."""
    pri = np.asarray(priors, float)

    def g(x):
        x = np.asarray(x, float)
        p = np.stack([law.pdf(x) for law in laws])
        w = np.tensordot(pri, p, axes=1)
        return _safe_ratio(np.sum((pri[:, None] * p) ** 2, axis=0), w)

    return float(quad_piecewise(g))


# ----------------------------------------------------------------- weighted L2 projections
def moments_under(weight, cols) -> tuple[np.ndarray, np.ndarray]:
    """(E_w phi, Cov_w phi) by quadrature for an arbitrary dictionary of callables."""
    s = len(cols)
    mu = np.array([weight.expect(lambda x, c=c: c(x)) for c in cols])
    R = np.empty((s, s))
    for i in range(s):
        for j in range(i, s):
            R[i, j] = R[j, i] = weight.expect(lambda x, a=cols[i], b=cols[j]: a(x) * b(x))
    return mu, R - np.outer(mu, mu)


def cov_with(weight, cols, g: Func) -> tuple[np.ndarray, float, float]:
    """(Cov_w(phi, g), E_w g, Var_w g)."""
    eg = weight.expect(g)
    mu = np.array([weight.expect(lambda x, c=c: c(x)) for c in cols])
    cross = np.array([weight.expect(lambda x, c=c: c(x) * g(x)) for c in cols]) - mu * eg
    var = weight.expect(lambda x: g(x) ** 2) - eg ** 2
    return cross, eg, var


@dataclass
class Projection:
    k: np.ndarray          # coefficients of the centered columns
    a0: float              # constant term, so that a0 + k . phi approximates g
    kappa: float           # captured fraction ||Pi g||^2 / ||g||^2 (Ku-LSU reading)
    cov_phi: np.ndarray
    cross: np.ndarray


def l2_projection(weight, cols, g: Func, moments=None) -> Projection:
    """Least-squares projection of g on span{1, phi} in L2(weight).

    `moments` may carry a precomputed (E_w phi, Cov_w phi) so that several targets
    share one quadrature pass over the Gram.
    """
    mu, C = moments_under(weight, cols) if moments is None else moments
    cross, eg, var = cov_with(weight, cols, g)
    k = np.linalg.solve(C, cross)
    return Projection(k, float(eg - k @ mu), float(k @ cross / var) if var > 0 else float("nan"), C, cross)


def kappa(weight, cols, g: Func) -> float:
    return l2_projection(weight, cols, g).kappa


def mixture_knots(laws: Sequence[Law]) -> np.ndarray:
    extra = np.concatenate([np.asarray(law.knots, float) for law in laws]) if laws else np.array([])
    return np.unique(np.concatenate([KNOTS, extra]))


def risk_of_rule(laws: Sequence[Law], priors: Sequence[float], decide) -> float:
    """Error probability of a deterministic rule x -> class index, by quadrature."""
    pri = np.asarray(priors, float)
    knots = mixture_knots(laws)

    def g(x):
        x = np.asarray(x, float)
        p = np.stack([law.pdf(x) for law in laws])
        return (pri[:, None] * p)[decide(x), np.arange(x.size)]

    return float(1.0 - quad_piecewise(g, knots))
