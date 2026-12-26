"""Hermite dictionaries with exact rational moments (Gaussian / Laplace).

Columns are the probabilists' Hermite polynomials He_k, k = 1..s, whose coefficients
are integers; the Gaussian and Laplace moment sequences are rational, so the whole
normal system F_lambda K = Y can be solved in exact arithmetic at lambda in {0, 1/2, 1}.
J is invariant under rescaling of the columns, so the polynomials are left unnormalised.
"""
from __future__ import annotations

from fractions import Fraction as Fr
from math import comb, factorial

import numpy as np


def he_coeffs(k: int) -> list[int]:
    """Coefficients of He_k, lowest power first (He_{k+1} = x He_k - k He_{k-1})."""
    prev, cur = [1], [0, 1]
    if k == 0:
        return prev
    for j in range(1, k):
        nxt = [0] + cur + [0]
        nxt = nxt[:len(nxt) - 1]
        nxt = [0] * (len(cur) + 1)
        for i, c in enumerate(cur):
            nxt[i + 1] += c
        for i, c in enumerate(prev):
            nxt[i] -= j * c
        prev, cur = cur, nxt
    return cur


def normal_moment(j: int) -> Fr:
    """E[Z^j] for a standard normal: (j-1)!! for even j."""
    if j % 2:
        return Fr(0)
    return Fr(factorial(j) // (2 ** (j // 2) * factorial(j // 2)))


def laplace_moment(j: int) -> Fr:
    """E[X^j] for the unit-variance Laplace (scale b = 1/sqrt(2)): j! * 2^{-j/2}, even j."""
    if j % 2:
        return Fr(0)
    return Fr(factorial(j), 2 ** (j // 2))


def shifted(moment, delta: Fr):
    """Moment sequence of X + delta from that of X (exact for rational delta)."""
    def m(j: int) -> Fr:
        return sum(Fr(comb(j, i)) * delta ** i * moment(j - i) for i in range(j + 1))
    return m


def poly_moment(c: list[int], moment) -> Fr:
    return sum(Fr(ci) * moment(i) for i, ci in enumerate(c) if ci)


def poly_mul(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] += ai * bj
    return out


def class_moments_exact(s: int, moment) -> tuple[list[Fr], list[list[Fr]]]:
    """(mu, C) of the dictionary He_1..He_s under a law with the given moment sequence."""
    cols = [he_coeffs(k) for k in range(1, s + 1)]
    mu = [poly_moment(c, moment) for c in cols]
    C = [[poly_moment(poly_mul(cols[i], cols[j]), moment) - mu[i] * mu[j] for j in range(s)]
         for i in range(s)]
    return mu, C


def solve_exact(A: list[list[Fr]], y: list[Fr]) -> list[Fr]:
    """Exact Gaussian elimination with partial pivoting on Fractions."""
    n = len(y)
    M = [row[:] + [y[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            raise ZeroDivisionError("singular exact system")
        M[col], M[piv] = M[piv], M[col]
        inv = Fr(1) / M[col][col]
        M[col] = [v * inv for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def j_lambda_exact(s: int, moment_m, moment_n, lam: Fr) -> tuple[float, list[float]]:
    """(J_lambda, K) for the He_1..He_s dictionary in exact arithmetic, returned as floats."""
    mu_m, C_m = class_moments_exact(s, moment_m)
    mu_n, C_n = class_moments_exact(s, moment_n)
    F = [[lam * C_m[i][j] + (1 - lam) * C_n[i][j] for j in range(s)] for i in range(s)]
    Y = [mu_n[i] - mu_m[i] for i in range(s)]
    K = solve_exact(F, Y)
    return float(sum(Y[i] * K[i] for i in range(s))), [float(v) for v in K]


class HermiteColumn:
    """Float evaluation of He_k for the sign / Monte-Carlo checks."""

    def __init__(self, k: int):
        self.k = k
        self.a = float(k)                      # degree, so admissibility helpers keep working
        self.parity = "even" if k % 2 == 0 else "odd"
        self.label = f"He_{k}"
        self._c = np.array(he_coeffs(k), float)

    def __call__(self, x) -> np.ndarray:
        return np.polynomial.polynomial.polyval(np.asarray(x, float), self._c)


def hermite(s: int) -> list[HermiteColumn]:
    return [HermiteColumn(k) for k in range(1, s + 1)]


def cond_scaled(F: np.ndarray) -> float:
    """Condition number after normalising every column to unit metric variance -- the only
    scale-free reading of the conditioning gate (a dictionary may be rescaled freely)."""
    d = np.sqrt(np.abs(np.diag(F)))
    d = np.where(d > 0, d, 1.0)
    return float(np.linalg.cond(F / np.outer(d, d)))
