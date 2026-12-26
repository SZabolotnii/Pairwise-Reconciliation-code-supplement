#!/usr/bin/env python3
"""Ризик S1 для листа в SPL: чи є ефект просто гетероскедастичним ДА.

Заперечення рецензента: «неоднорідність коваріацій -- відома річ, ваш результат
є окремим випадком квадратичного/гетероскедастичного дискримінантного аналізу».

Відповідь має бути показана, а не заявлена: тут коваріації базисних функцій
різняться між гіпотезами НАВІТЬ КОЛИ ЗАВАДА В УСІХ ГІПОТЕЗ ОДНА Й ТА САМА.
Причина -- нелінійність базису: зсув сигналу змінює моменти phi_i(x) навіть
за незмінного закону завади. За s=1 цього не стається.

Тому експеримент: однакова завада для всіх гіпотез (один і той самий skew),
різняться лише рівні сигналу. Вимірюються:
    het   -- відносний розкид C^(m) навколо середньої, у просторі базису;
    gap   -- P(немає переможця Кондорсе), тобто частота відмови схеми.
"""
import json
import sys

import numpy as np

sys.path.insert(0, 'verification')
from p2_intransitivity import Scenario, Whitener, moments, pairwise_rules  # noqa: E402

SEED = 20260817


def measure(sc, s, kind='power', n_mom=300_000, n_eval=400_000, seed=SEED):
    rng = np.random.default_rng(seed)
    wh = Whitener(sc, kind, s, 120_000, rng)
    mus, Cs = moments(sc, wh, kind, s, n_mom, rng)
    Cb = Cs.mean(0)
    het = float(np.mean([np.linalg.norm(C - Cb) for C in Cs]) / np.linalg.norm(Cb))
    K = pairwise_rules(mus, Cs)
    X = np.concatenate([sc.sample(m, n_eval // sc.M, rng) for m in range(sc.M)])
    Phi = wh(X, kind, s)
    out = np.zeros((len(X), sc.M), int)
    for (m, n), (k, c, _) in K.items():
        win_n = (Phi - c) @ k > 0
        out[:, n] += win_n
        out[:, m] += ~win_n
    gap = float((~(out == sc.M - 1).any(axis=1)).mean())
    return het, gap


if __name__ == '__main__':
    out = {}
    SKEW = 1.2                      # ОДНА завада для всіх гіпотез
    CONFIGS = [
        ('M=4 рівні 0/0.4/0.8/1.2', [0.0, 0.4, 0.8, 1.2]),
        ('M=4 рівні 0/0.2/0.4/0.6', [0.0, 0.2, 0.4, 0.6]),
        ('M=5 рівні 0…0.8', [0.0, 0.2, 0.4, 0.6, 0.8]),
        ('M=5 рівні 0…0.4', [0.0, 0.1, 0.2, 0.3, 0.4]),
    ]
    print(f'СПІЛЬНА завада для всіх гіпотез (skew={SKEW}); різняться лише рівні\n')
    print(f'{"конфігурація":>26}{"s":>3}{"розкид C⁽ᵐ⁾":>14}{"P(прогалина)":>14}')
    rows = []
    for name, lv in CONFIGS:
        sc = Scenario(lv, [SKEW] * len(lv))
        for s in (1, 2, 3, 4):
            het, gap = measure(sc, s)
            rows.append({'cfg': name, 's': s, 'het': het, 'gap': gap})
            print(f'{name[:26]:>26}{s:>3}{het:>14.5f}{gap:>14.5f}')
        print()
    out['common_noise'] = rows

    print('Контроль: за s=1 розкид має бути нульовий (одновимірний простір,')
    print('дисперсія x не залежить від зсуву), і прогалина -- теж.')
    json.dump(out, open('verification/results_s1_risk.json', 'w'), indent=1)
    print('\nЗаписано verification/results_s1_risk.json')
