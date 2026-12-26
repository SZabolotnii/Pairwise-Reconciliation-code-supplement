#!/usr/bin/env python3
"""P3: чи дає мінімаксний спільний параметр PATP-базису виграш понад шум.

За M гіпотез параметр alpha дробово-степеневого базису мусить бути ОДИН на всі
пари. Порівнюються правила його вибору:

  power          звичайний степеневий базис {x, x^2, ...} -- історичний край
                 (ранні праці школи);
  alpha=1        знакова степенева драбина p = 1,2,3 -- край PATP;
  alpha_mean     максимізує СЕРЕДНЄ J по парах;
  alpha_pair     середнє з попарно-оптимальних alpha_{mn} (наївне перенесення
                 бінарної логіки препринта на M гіпотез);
  alpha_minimax  максимізує МІНІМУМ J по парах -- запропоноване правило;
  alpha_oracle   мінімізує фактичну похибку (недосяжна межа, лише як орієнтир).

Арбітр — не J, а фактична похибка узгодженого M-альтернативного правила
    g_m(x) = phi^T S_W^{-1} mu^(m) - 1/2 mu^(m)T S_W^{-1} mu^(m),  S_W = sum_m pi_m C^(m)
на свіжій вибірці. Додатково — похибка найгіршого класу, бо саме її контролює
мінімаксний критерій.
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'verification')
from p2_intransitivity import Scenario, raw_basis          # noqa: E402

SEED = 20260817
# a=1/2 виключено -- базис там вироджений (усі показники -> 1)
ALPHAS = np.array([a for a in np.round(np.arange(0.0, 1.001, 0.05), 3)
                   if abs(a - 0.5) > 1e-9])


def patp_exponents(alpha, s):
    """Опублікована квадратична мапа PATP (Form-B), arXiv:2605.14610 eq. 29:
        p_i(a) = 1/i + (4 - i - 3/i) a + (2i - 4 + 2/i) a^2
    p_1 = 1 за будь-якого a. Кінці: a=0 -> 1, 1/2, 1/3, ... (компресивний);
    a=1 -> 1, 2, 3, ... (знакова степенева драбина). a=1/2 ВИРОДЖЕНИЙ (усі p_i=1).
    Означення взято з ../Patola-diss/src/aefiltering/basis.py::FractionalBasis.
    """
    return [(1.0 / i) + (4.0 - i - 3.0 / i) * alpha + (2.0 * i - 4.0 + 2.0 / i) * alpha**2
            for i in range(1, s + 1)]


def patp(x, alpha, s):
    if alpha is None:                       # окремий арм: звичайний степеневий базис
        return np.stack([x**i for i in range(1, s + 1)], axis=1)
    return np.stack([np.sign(x) * np.abs(x)**p for p in patp_exponents(alpha, s)],
                    axis=1)


def stats(sc, alpha, s, n, rng):
    mus, Cs = [], []
    for m in range(sc.M):
        P = patp(sc.sample(m, n, rng), alpha, s)
        mus.append(P.mean(axis=0))
        Cs.append(np.cov(P, rowvar=False, ddof=1).reshape(s, s))
    return np.array(mus), np.array(Cs)


def pair_J(mus, Cs):
    """J_{mn} = Y^T (C^m + C^n)^{-1} Y для всіх пар."""
    out = {}
    for m in range(len(mus)):
        for n in range(m + 1, len(mus)):
            Y = mus[n] - mus[m]
            try:
                out[(m, n)] = float(Y @ np.linalg.solve(Cs[m] + Cs[n], Y))
            except np.linalg.LinAlgError:
                out[(m, n)] = 0.0
    return out


def error_rates(sc, alpha, s, mus, Cs, n, rng):
    """Похибка узгодженого правила на спільній S_W: загальна і найгіршого класу."""
    SW = Cs.mean(axis=0)
    try:
        A = np.linalg.solve(SW, mus.T).T                 # (M, s)
    except np.linalg.LinAlgError:
        return 1.0, 1.0
    b = -0.5 * np.einsum('ms,ms->m', A, mus)
    per_class = []
    for m in range(sc.M):
        P = patp(sc.sample(m, n, rng), alpha, s)
        pred = (P @ A.T + b).argmax(axis=1)
        per_class.append(float((pred != m).mean()))
    return float(np.mean(per_class)), float(np.max(per_class))


def sweep(sc, s, n_mom=200_000, n_eval=120_000, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for a in list(ALPHAS) + [None]:
        mus, Cs = stats(sc, a, s, n_mom, rng)
        J = pair_J(mus, Cs)
        err, err_worst = error_rates(sc, a, s, mus, Cs, n_eval, rng)
        rows.append({'alpha': a if a is None else float(a),
                     'J': J, 'err': err, 'err_worst': err_worst})
    return rows


def select(rows):
    """Правила вибору alpha за таблицею розгортки."""
    rows = [r for r in rows if r['alpha'] is not None]
    keys = list(rows[0]['J'].keys())
    Jm = np.array([[r['J'][k] for k in keys] for r in rows])     # (alpha, pair)
    Jn = Jm / np.maximum(Jm.max(axis=0, keepdims=True), 1e-300)  # нормовані на пару
    al = np.array([r['alpha'] for r in rows])

    a_mean = al[Jn.mean(axis=1).argmax()]
    a_minimax = al[Jn.min(axis=1).argmax()]
    a_pair = float(np.mean([al[Jm[:, j].argmax()] for j in range(len(keys))]))
    a_pair = float(al[np.abs(al - a_pair).argmin()])             # на сітку
    a_oracle = al[np.array([r['err'] for r in rows]).argmin()]
    return {'power': None, 'alpha=1': 1.0, 'alpha_mean': float(a_mean),
            'alpha_pair': a_pair, 'alpha_minimax': float(a_minimax),
            'alpha_oracle': float(a_oracle)}


def evaluate(sc, s, seeds=(0, 1, 2, 3, 4)):
    per_seed = []
    for i in seeds:
        rows = sweep(sc, s, seed=SEED + 100 * i)
        sel = select(rows)
        idx = {r['alpha']: r for r in rows}
        per_seed.append({k: (idx[v]['err'], idx[v]['err_worst'], v)
                         for k, v in sel.items()})
    keys = per_seed[0].keys()
    out = {}
    for k in keys:
        e = np.array([p[k][0] for p in per_seed])
        w = np.array([p[k][1] for p in per_seed])
        av = [p[k][2] for p in per_seed]
        a = float('nan') if av[0] is None else float(np.mean(av))
        out[k] = {'err': float(e.mean()), 'err_sd': float(e.std()),
                  'err_worst': float(w.mean()), 'alpha': a}
    return out


SCENARIOS = [
    ('M=3 помірне рознесення, різні форми',
     Scenario([0.0, 1.5, 3.0], [0.2, 1.0, 1.8]), 3),
    ('M=4 помірне рознесення, різні форми',
     Scenario([0.0, 1.5, 3.0, 4.5], [0.2, 1.6, 0.4, 1.8]), 3),
    ('M=4 рознесені, однакові форми',
     Scenario([0.0, 2.0, 4.0, 6.0], [1.0, 1.0, 1.0, 1.0]), 3),
    ('M=5 близькі, різні форми (режим P2)',
     Scenario([0.0, 0.04, 1.28, 1.39, 1.45], [0.05, 1.83, 1.36, 0.39, 1.39]), 3),
    ('M=3 важкі хвости, різні форми',
     Scenario([0.0, 1.2, 2.4], [1.9, 0.1, 1.4]), 4),
]

if __name__ == '__main__':
    out = {}
    for name, sc, s in SCENARIOS:
        print(f'\n=== {name}  (s={s}) ===')
        res = evaluate(sc, s)
        print(f'{"правило":>16}{"alpha":>8}{"похибка":>10}{"±sd":>9}{"найгірш. клас":>15}')
        base = res['power']['err']
        for k, v in res.items():
            mark = ''
            if k not in ('power', 'alpha_oracle'):
                d = (base - v['err']) / max(base, 1e-12)
                mark = f'   {d:+.1%} до power'
            print(f'{k:>16}{v["alpha"]:>8.2f}{v["err"]:>10.4f}'
                  f'{v["err_sd"]:>9.4f}{v["err_worst"]:>15.4f}{mark}')
        out[name] = res
    json.dump(out, open('verification/results_p3.json', 'w'), indent=1)
    print('\nЗаписано verification/results_p3.json')
