"""The SPL panel: 120 M-ary configurations of Pearson-III noise at shifted levels.

The generator is the one frozen for the SPL letter (verification/basis_parity_sweep.py):
rng(2026), M ~ U{3,4,5}, levels = sorted U(0, 2.5) shifted to start at 0, skews ~ U(0, 1.9).
The draws are reproduced here rather than imported so that `study/` stays self-contained;
tests/test_bridge_spl.py checks them against the frozen results_v8_table1.json and against
the original module when the sibling directory is present.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

from . import laws
from .laws import Law

CONFIG_SEED = 2026          # generator seed of the SPL sweep
EVAL_SEED = 20260817        # evaluation seed of the SPL tables (v1/v4/v8)
N_CONFIGS = 120


@dataclass(frozen=True)
class SplConfig:
    index: int
    levels: tuple[float, ...]
    skews: tuple[float, ...]

    @property
    def M(self) -> int:
        return len(self.levels)

    def sample(self, m: int, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.levels[m] + _noise(n, self.skews[m], rng)

    def logpdf(self, x: np.ndarray, m: int) -> np.ndarray:
        return _logpdf(np.asarray(x, float), self.levels[m], self.skews[m])

    def log_matrix(self, x: np.ndarray) -> np.ndarray:
        return np.stack([self.logpdf(x, m) for m in range(self.M)], axis=1)

    def laws(self) -> list[Law]:
        return [laws.affine(laws.pearson3(s), shift=a) for a, s in zip(self.levels, self.skews)]


def _noise(n: int, skew: float, rng: np.random.Generator) -> np.ndarray:
    """Standardized gamma: mean 0, variance 1, skewness `skew` (verification/p2_intransitivity)."""
    if skew == 0.0:
        return rng.standard_normal(n)
    k = 4.0 / skew ** 2
    return (rng.gamma(k, 1.0, size=n) - k) / np.sqrt(k)


def _logpdf(x: np.ndarray, a: float, skew: float) -> np.ndarray:
    """log p(x) of level `a` and skewness `skew` (verification/basis_parity_sweep.logpdf)."""
    if skew == 0.0:
        return sps.norm.logpdf(x, loc=a, scale=1.0)
    k = 4.0 / skew ** 2
    z = (x - a) * np.sqrt(k) + k
    out = np.full_like(x, -np.inf)
    ok = z > 0
    out[ok] = sps.gamma.logpdf(z[ok], k) + 0.5 * np.log(k)
    return out


def configs(n: int = N_CONFIGS) -> list[SplConfig]:
    rng = np.random.default_rng(CONFIG_SEED)
    out = []
    for t in range(n):
        M = int(rng.integers(3, 6))
        lv = np.sort(rng.uniform(0, 2.5, M))
        lv = lv - lv[0]
        sk = rng.uniform(0.0, 1.9, M)
        out.append(SplConfig(t, tuple(float(v) for v in lv), tuple(float(v) for v in sk)))
    return out


class Whitener:
    """Affine change of dictionary by the pooled covariance -- conditioning only.

    The decision rules of rules.py are invariant under phi -> A phi + b, so this changes
    no reported error rate; it takes cond(F) from ~1e6 to ~1e1 on the power dictionary.
    """

    def __init__(self, cols, config: SplConfig, n: int, rng: np.random.Generator):
        from .basis import features
        X = np.concatenate([config.sample(m, n // config.M, rng) for m in range(config.M)])
        P = features(cols, X)
        self.cols = cols
        self.mean = P.mean(axis=0)
        C = np.atleast_2d(np.cov(P, rowvar=False, ddof=1))
        w, V = np.linalg.eigh(C)
        self.W = V @ np.diag(np.maximum(w, 1e-300) ** -0.5) @ V.T

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from .basis import features
        return (features(self.cols, x) - self.mean) @ self.W


def class_moments(config: SplConfig, wh: Whitener, n: int, rng: np.random.Generator):
    mus, Cs = [], []
    for m in range(config.M):
        P = wh(config.sample(m, n, rng))
        mus.append(P.mean(axis=0))
        Cs.append(np.atleast_2d(np.cov(P, rowvar=False, ddof=1)))
    return np.array(mus), np.array(Cs)
