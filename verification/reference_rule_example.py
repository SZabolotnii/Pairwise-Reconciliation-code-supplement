#!/usr/bin/env python3
"""Reference-hypothesis rule of the predecessor (2010, p. 25; 2024, eq. 25) on an exact example.

The general decision structure there compares every hypothesis with one reference H_0 and takes
the largest statistic (H_0 itself scores zero). It decides for every x up to ties. This script
shows, in exact rational arithmetic, that (a) its answer depends on which hypothesis is the
reference and (b) it can overrule a hypothesis that wins all its duels.

Laws (the closed-form example of the letter): H1 = N(0,1), H2 = 1/4 + Exp(1) - 1,
H3 = N(7/4, 1); dictionary (x, x^2); normal system (C_m + C_n) K = mu_n - mu_m, mid-point
threshold. "n beats m" iff Lambda_mn(x) > 0.
"""
from fractions import Fraction as F
from math import comb, factorial


def raw(level, central):
    return [sum(comb(k, j) * level ** (k - j) * central[j] for j in range(k + 1)) for k in range(5)]


GAUSS = [F(1), F(0), F(1), F(0), F(3)]
EXPO = [sum(comb(k, j) * factorial(j) * F(-1) ** (k - j) for j in range(k + 1)) for k in range(5)]
MOM = {1: raw(F(0), GAUSS), 2: raw(F(1, 4), EXPO), 3: raw(F(7, 4), GAUSS)}


def duel(m, n):
    a, b = MOM[m], MOM[n]
    f = [[sum(v[i + j] - v[i] * v[j] for v in (a, b)) for j in (1, 2)] for i in (1, 2)]
    y = [b[i] - a[i] for i in (1, 2)]
    det = f[0][0] * f[1][1] - f[0][1] * f[1][0]
    k = [(y[0] * f[1][1] - y[1] * f[0][1]) / det, (f[0][0] * y[1] - f[1][0] * y[0]) / det]
    k0 = -sum(k[i - 1] * (a[i] + b[i]) for i in (1, 2)) / 2
    return lambda x: k0 + k[0] * x + k[1] * x * x


L = {(m, n): duel(m, n) for m in MOM for n in MOM if m != n}


def condorcet(x):
    won = [n for n in MOM if all(L[m, n](x) > 0 for m in MOM if m != n)]
    return won[0] if won else None


def reference(x, r):
    score = {n: (F(0) if n == r else L[r, n](x)) for n in MOM}
    return max(score, key=score.get)


if __name__ == "__main__":
    # coefficients printed in the letter: Lambda_12(0) = 39/4672, Lambda_13(0) = -49/64
    assert L[1, 2](F(0)) == F(39, 4672) and L[1, 3](F(0)) == -F(49, 64)
    grid = [F(i, 100) for i in range(-600, 801)]
    for r in MOM:
        bad = [x for x in grid if condorcet(x) not in (None, reference(x, r))]
        print(f"reference H{r}: overrules the Condorcet winner at {len(bad)} grid points",
              [(str(x), f"winner H{condorcet(x)}", f"rule H{reference(x, r)}") for x in bad[:1] + bad[-1:]])
    dep = [x for x in grid if len({reference(x, r) for r in MOM}) > 1]
    print("answer depends on the reference at", len(dep), "grid points; first/last:",
          [(str(x), [reference(x, r) for r in MOM], condorcet(x)) for x in dep[:1] + dep[-1:]])
