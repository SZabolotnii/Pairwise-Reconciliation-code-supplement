"""M-ary decision rules on a fixed feature map, all built from class moments only.

Five inherited completions of the pairwise scheme (SPL letter) plus the posterior
projection of section 3 and the density oracle:

    lin         nearest class mean in x (the s = 1 pairwise scheme)
    pooled      shared within-class metric, argmax of the linear scores (Rao/LDA)
    qda         Gaussian QDA in feature space
    coupling    Wu-Lin-Weng pairwise coupling (method 2) with a Gaussian calibration
    copeland    pairwise wins, ties broken by the summed standardised margin
    posterior   argmax of the projected posteriors (this paper)
    bayes       argmax of pi_m p_m with known densities (oracle ceiling)
"""
from __future__ import annotations

import numpy as np

from .projection import mary_projection, mary_scores


def pairwise_directions(mus: np.ndarray, Cs: np.ndarray) -> dict:
    """Deflection-optimal K, centre and J for every unordered pair."""
    out = {}
    for i in range(len(mus)):
        for j in range(i + 1, len(mus)):
            F = Cs[i] + Cs[j]
            Y = mus[j] - mus[i]
            K = np.linalg.solve(F, Y)
            out[(i, j)] = {"K": K, "c": 0.5 * (mus[i] + mus[j]), "J": float(K @ Y),
                           "var_i": float(K @ Cs[i] @ K), "var_j": float(K @ Cs[j] @ K),
                           "cond": float(np.linalg.cond(F))}
    return out


def pairwise_tables(Phi: np.ndarray, mus: np.ndarray, Cs: np.ndarray, pw: dict | None = None):
    """(wins, margin, R) for the pairwise statistics on the rows of Phi."""
    M = len(mus)
    pw = pw or pairwise_directions(mus, Cs)
    n = Phi.shape[0]
    wins = np.zeros((n, M), int)
    margin = np.zeros((n, M))
    R = np.full((n, M, M), 0.5)
    for (i, j), d in pw.items():
        lam = (Phi - d["c"]) @ d["K"]
        win_j = lam > 0
        wins[:, j] += win_j
        wins[:, i] += ~win_j
        std = lam / np.sqrt(d["J"]) if d["J"] > 0 else np.zeros_like(lam)
        margin[:, j] += std
        margin[:, i] -= std
        li = _gauss_logpdf(lam, -0.5 * d["J"], d["var_i"])
        lj = _gauss_logpdf(lam, +0.5 * d["J"], d["var_j"])
        rj = 1.0 / (1.0 + np.exp(np.clip(li - lj, -700, 700)))
        R[:, j, i] = rj
        R[:, i, j] = 1.0 - rj
    return wins, margin, R


def _gauss_logpdf(z, m, v):
    return -0.5 * np.log(2 * np.pi * v) - 0.5 * (z - m) ** 2 / v


def condorcet_failure(wins: np.ndarray, M: int) -> np.ndarray:
    """Rows with no Condorcet winner (nobody beats all M-1 opponents)."""
    return ~(wins == M - 1).any(axis=1)


def copeland(wins: np.ndarray, margin: np.ndarray) -> np.ndarray:
    tied = wins == wins.max(axis=1, keepdims=True)
    return np.where(tied, margin, -np.inf).argmax(axis=1)


def pooled(Phi: np.ndarray, mus: np.ndarray, Cs: np.ndarray) -> np.ndarray:
    A = np.linalg.solve(Cs.mean(axis=0), mus.T).T
    b = -0.5 * np.einsum("ms,ms->m", A, mus)
    return (Phi @ A.T + b).argmax(axis=1)


def qda(Phi: np.ndarray, mus: np.ndarray, Cs: np.ndarray) -> np.ndarray:
    Cinv = np.array([np.linalg.inv(c) for c in Cs])
    logdet = np.array([np.linalg.slogdet(c)[1] for c in Cs])
    d = Phi[:, None, :] - mus[None, :, :]
    return (-0.5 * logdet[None, :] - 0.5 * np.einsum("nms,mst,nmt->nm", d, Cinv, d)).argmax(axis=1)


def coupling(R: np.ndarray) -> np.ndarray:
    """Wu-Lin-Weng (2004) method 2; R[:, i, j] estimates P(i | i or j)."""
    n, M = R.shape[0], R.shape[1]
    Q = np.zeros((n, M, M))
    for i in range(M):
        for j in range(M):
            if i == j:
                Q[:, i, i] = sum(R[:, k, i] ** 2 for k in range(M) if k != i)
            else:
                Q[:, i, j] = -R[:, j, i] * R[:, i, j]
    A = np.zeros((n, M + 1, M + 1))
    A[:, :M, :M] = Q
    A[:, :M, M] = 1.0
    A[:, M, :M] = 1.0
    b = np.zeros((n, M + 1))
    b[:, M] = 1.0
    return np.linalg.solve(A, b[..., None])[:, :M, 0].argmax(axis=1)


def posterior(Phi: np.ndarray, mus: np.ndarray, Cs: np.ndarray, priors) -> np.ndarray:
    return mary_scores(mary_projection(mus, Cs, priors), Phi).argmax(axis=1)


def nearest_mean(x: np.ndarray, means: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(x, float)[:, None] - np.asarray(means, float)[None, :]).argmin(axis=1)


def bayes(logpdfs: np.ndarray) -> np.ndarray:
    """logpdfs[n, m] = log(pi_m p_m(x_n)) (priors folded in by the caller)."""
    return np.asarray(logpdfs, float).argmax(axis=1)
