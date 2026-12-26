#!/usr/bin/env python3
"""Зведений свіп: парність базису × відмови × виграш агрегації.

Три питання, від яких залежить рамка листа:

  Q-A. Чи підтверджується парність як механізм на широкому свіпі
       (замість 22 конфігурацій -- 120, як у первісному P2).
  Q-B. Чи тримається виграш агрегації на МІШАНОМУ базисі -- бо саме там
       відмови є, а отже саме там агрегація потрібна. Досі виграш
       вимірювався на PATP, тобто вже на непарному базисі.
  Q-C. Що краще практично: лишити мішаний базис і агрегувати, чи просто
       перейти на непарний? Це вирішує, чим є агрегація у листі --
       головним результатом чи запасним варіантом.

Порівнюються три базиси однакової розмірності s=3:
    mixed  {x, x^2, x^3}          -- класичний степеневий, мішана парність
    odd    {x, x^3, x^5}          -- лише непарні
    patp1  {x, sgn(x)x^2, x^3}    -- знаковий PATP за alpha=1, лише непарні

Метрики на конфігурацію та базис:
    gap       P(немає переможця Кондорсе) -- частота відмови попарної схеми
    copeland  похибка агрегації за числом перемог
    pooled    похибка узгодженого правила на спільній S_W
    bayes     похибка байєсового правила за відомими щільностями (межа знизу)
"""
import json
import sys

import numpy as np
from scipy import stats as sps

sys.path.insert(0, 'verification')
from p2_intransitivity import Scenario, pairwise_rules            # noqa: E402

SEED = 20260817
S = 3

BASES = {
    'mixed': lambda x: np.stack([x, x**2, x**3], 1),
    'odd':   lambda x: np.stack([x, x**3, x**5], 1),
    'patp1': lambda x: np.stack([x, np.sign(x) * x**2, x**3], 1),
}


def logpdf(x, a, skew):
    if skew == 0.0:
        return sps.norm.logpdf(x, loc=a, scale=1.0)
    k = 4.0 / skew**2
    z = (x - a) * np.sqrt(k) + k
    out = np.full_like(x, -np.inf)
    ok = z > 0
    out[ok] = sps.gamma.logpdf(z[ok], k) + 0.5 * np.log(k)
    return out


def evaluate(sc, f, n_mom=150_000, n_ev=200_000, seed=SEED):
    rng = np.random.default_rng(seed)
    Xw = np.concatenate([sc.sample(m, 60_000 // sc.M, rng) for m in range(sc.M)])
    P = f(Xw)
    mean = P.mean(0)
    C = np.cov(P, rowvar=False, ddof=1)
    w, V = np.linalg.eigh(C)
    W = V @ np.diag(np.maximum(w, 1e-300)**-0.5) @ V.T
    tr = lambda x: (f(x) - mean) @ W                              # noqa: E731

    mus, Cs = [], []
    for m in range(sc.M):
        Q = tr(sc.sample(m, n_mom, rng))
        mus.append(Q.mean(0))
        Cs.append(np.cov(Q, rowvar=False, ddof=1))
    mus, Cs = np.array(mus), np.array(Cs)
    K = pairwise_rules(mus, Cs)

    SW = Cs.mean(0)
    A = np.linalg.solve(SW, mus.T).T
    b = -0.5 * np.einsum('ms,ms->m', A, mus)

    gaps, e_cop, e_pool, e_bay = [], [], [], []
    for m in range(sc.M):
        x = sc.sample(m, n_ev, rng)
        Phi = tr(x)
        out = np.zeros((len(x), sc.M), int)
        for (i, j), (k, c, _) in K.items():
            win = (Phi - c) @ k > 0
            out[:, j] += win
            out[:, i] += ~win
        gaps.append((~(out == sc.M - 1).any(1)).mean())
        e_cop.append((out.argmax(1) != m).mean())
        e_pool.append(((Phi @ A.T + b).argmax(1) != m).mean())
        L = np.stack([logpdf(x, sc.levels[j], sc.skews[j]) for j in range(sc.M)], 1)
        e_bay.append((L.argmax(1) != m).mean())
    return (float(np.mean(gaps)), float(np.mean(e_cop)),
            float(np.mean(e_pool)), float(np.mean(e_bay)))


if __name__ == '__main__':
    rng = np.random.default_rng(2026)
    rows = []
    for t in range(120):
        M = int(rng.integers(3, 6))
        lv = np.sort(rng.uniform(0, 2.5, M))
        lv -= lv[0]
        sc = Scenario(lv, rng.uniform(0.0, 1.9, M))
        rec = {'M': M}
        ok = True
        for name, f in BASES.items():
            try:
                g, c, p, bay = evaluate(sc, f)
            except np.linalg.LinAlgError:
                ok = False
                break
            rec[name] = {'gap': g, 'copeland': c, 'pooled': p, 'bayes': bay}
        if ok:
            rows.append(rec)
    print(f'придатних конфігурацій: {len(rows)} із 120\n')

    print('=== Q-A. Парність як механізм ===\n')
    print(f'{"базис":>8}{"медіана gap":>14}{"максимум":>11}{"> 1%":>8}{"> 5%":>7}')
    for name in BASES:
        g = np.array([r[name]['gap'] for r in rows])
        print(f'{name:>8}{np.median(g):>14.5f}{g.max():>11.5f}'
              f'{(g > 0.01).sum():>8}{(g > 0.05).sum():>7}')

    print('\n=== Q-B. Виграш агрегації проти пулінгу, окремо за базисом ===\n')
    print(f'{"базис":>8}{"медіана виграшу":>18}{"кращий у":>11}{"макс":>10}')
    for name in BASES:
        d = np.array([r[name]['pooled'] - r[name]['copeland'] for r in rows])
        print(f'{name:>8}{np.median(d):>+18.5f}{f"{(d>0).sum()}/{len(d)}":>11}'
              f'{d.max():>+10.5f}')

    print('\n   те саме лише на конфігураціях із відчутними відмовами (gap > 1%):\n')
    sub = [r for r in rows if r['mixed']['gap'] > 0.01]
    print(f'   таких конфігурацій: {len(sub)}')
    if sub:
        for name in BASES:
            d = np.array([r[name]['pooled'] - r[name]['copeland'] for r in sub])
            print(f'{name:>8}{np.median(d):>+18.5f}{f"{(d>0).sum()}/{len(d)}":>11}'
                  f'{d.max():>+10.5f}')

    print('\n=== Q-C. Мішаний+агрегація проти простого переходу на непарний ===\n')
    mc = np.array([r['mixed']['copeland'] for r in rows])
    mp = np.array([r['mixed']['pooled'] for r in rows])
    oc = np.array([r['odd']['copeland'] for r in rows])
    op = np.array([r['odd']['pooled'] for r in rows])
    bay = np.array([r['mixed']['bayes'] for r in rows])
    print(f'{"стратегія":>34}{"медіана похибки":>18}{"розрив до Байєса":>19}')
    for lbl, v in (('мішаний + пулінг', mp), ('мішаний + агрегація', mc),
                   ('непарний + пулінг', op), ('непарний + агрегація', oc)):
        print(f'{lbl:>34}{np.median(v):>18.5f}{np.median(v - bay):>19.5f}')
    print(f'\n{"байєсова межа":>34}{np.median(bay):>18.5f}')
    print(f'\nнепарний+агрегація кращий за мішаний+агрегацію у '
          f'{(oc < mc).sum()}/{len(rows)} конфігурацій')
    print(f'медіанна різниця (мішаний+агр − непарний+агр): {np.median(mc - oc):+.5f}')

    json.dump(rows, open('verification/results_basis_parity_sweep.json', 'w'), indent=1)
    print('\nЗаписано verification/results_basis_parity_sweep.json')
