#!/usr/bin/env python3
"""P5: конструктивна пара для С1 -- діагностика застосовності + агрегація турніру.

Частина 1 (діагностика). Оцінка частоти інтранзитивності pi_hat за навчальною
вибіркою. Перевіряється не "чи рівні C^(m)", а практично корисне: чи багато
втратимо, користуючись попарною схемою.

Частина 2 (агрегація). Коли цикли є, попарні КУ1-правила треба звести до одного
рішення. Порівнюються:
    pooled     узгоджене правило на спільній S_W (відмова від попарної оптимальності)
    copeland   найбільше попарних перемог, нічия -> менший індекс
    margin     нічия розв'язується сумою попарних відступів
    copeland_J попарні голоси зважені за J_{mn} (надійність пари)
    mfas       мінімальна множина дуг зі зворотним зв'язком, переможець -- перший
    bayes      істинне правило за відомими щільностями (недосяжна межа)

Турнірів на M вузлах лише 2^(M(M-1)/2), тому відповіді всіх агрегаторів
передобчислюються за шаблоном турніру й застосовуються векторно.
"""
import itertools
import json
import sys

import numpy as np
from scipy import stats as sps

sys.path.insert(0, 'verification')
from p2_intransitivity import Scenario                       # noqa: E402
from p3_minimax_alpha import patp                            # noqa: E402

SEED = 20260817


def logpdf(x, a, skew):
    """Щільність зсунутої стандартизованої гамми (або нормалі за skew=0)."""
    if skew == 0.0:
        return sps.norm.logpdf(x, loc=a, scale=1.0)
    k = 4.0 / skew**2
    z = (x - a) * np.sqrt(k) + k
    out = np.full_like(x, -np.inf)
    ok = z > 0
    out[ok] = sps.gamma.logpdf(z[ok], k) + 0.5 * np.log(k)
    return out


# ---------------------------------------------------------------- турніри

def pair_list(M):
    return [(m, n) for m in range(M) for n in range(m + 1, M)]


def enumerate_tournaments(M, Jw):
    """Для кожного шаблону турніру -- переможці за кожним агрегатором."""
    P = pair_list(M)
    npat = 1 << len(P)
    cope = np.empty(npat, np.int8)
    cope_j = np.empty(npat, np.int8)
    mfas = np.empty(npat, np.int8)
    cyc = np.empty(npat, bool)
    perms = list(itertools.permutations(range(M)))
    for pat in range(npat):
        W = np.zeros((M, M), bool)
        for b, (m, n) in enumerate(P):
            if pat >> b & 1:
                W[n, m] = True                    # перемагає n
            else:
                W[m, n] = True
        out = W.sum(1)
        cyc[pat] = not (np.sort(out) == np.arange(M)).all()
        cope[pat] = int(np.argmax(out))
        wj = np.array([sum(Jw[(min(i, j), max(i, j))] for j in range(M)
                           if j != i and W[i, j]) for i in range(M)])
        cope_j[pat] = int(np.argmax(wj))
        best, bi = -1, 0
        for pi, pm in enumerate(perms):
            agree = sum(W[pm[i], pm[j]] for i in range(M) for j in range(i + 1, M))
            if agree > best:
                best, bi = agree, pi
        mfas[pat] = perms[bi][0]
    return {'copeland': cope, 'copeland_J': cope_j, 'mfas': mfas, 'cycle': cyc}


def patterns(Phi, K, M):
    """Індекс шаблону турніру для кожного спостереження."""
    pat = np.zeros(Phi.shape[0], np.int64)
    for b, (m, n) in enumerate(pair_list(M)):
        k, c = K[(m, n)]
        pat |= ((Phi - c) @ k > 0).astype(np.int64) << b
    return pat


def margin_winner(Phi, K, M):
    """Сума попарних відступів -- окремий агрегатор, шаблоном не задається."""
    sc = np.zeros((Phi.shape[0], M))
    for (m, n) in pair_list(M):
        k, c = K[(m, n)]
        lam = (Phi - c) @ k
        sc[:, n] += lam
        sc[:, m] -= lam
    return sc.argmax(1)


# ---------------------------------------------------------------- модель

def fit(sc, alpha, s, n, rng):
    mus, Cs = [], []
    for m in range(sc.M):
        P = patp(sc.sample(m, n, rng), alpha, s)
        mus.append(P.mean(0))
        Cs.append(np.cov(P, rowvar=False, ddof=1).reshape(s, s))
    mus, Cs = np.array(mus), np.array(Cs)
    K, J = {}, {}
    for (m, n) in pair_list(sc.M):
        Y = mus[n] - mus[m]
        k = np.linalg.solve(Cs[m] + Cs[n], Y)
        K[(m, n)] = (k, 0.5 * (mus[m] + mus[n]))
        J[(m, n)] = float(Y @ k)
    return mus, Cs, K, J


def evaluate(sc, alpha, s, n_fit=200_000, n_eval=60_000, seed=SEED):
    rng = np.random.default_rng(seed)
    mus, Cs, K, J = fit(sc, alpha, s, n_fit, rng)
    tab = enumerate_tournaments(sc.M, J)

    SW = Cs.mean(0)
    A = np.linalg.solve(SW, mus.T).T
    b = -0.5 * np.einsum('ms,ms->m', A, mus)

    # діагностика: pi_hat на НАВЧАЛЬНІЙ вибірці (модельні параметри вже підігнані)
    Xd = np.concatenate([sc.sample(m, n_fit // sc.M, rng) for m in range(sc.M)])
    pi_hat = float(tab['cycle'][patterns(patp(Xd, alpha, s), K, sc.M)].mean())

    err = {k: [] for k in ('pooled', 'copeland', 'margin', 'copeland_J', 'mfas', 'bayes')}
    for m in range(sc.M):
        x = sc.sample(m, n_eval, rng)
        Phi = patp(x, alpha, s)
        pat = patterns(Phi, K, sc.M)
        err['pooled'].append((( Phi @ A.T + b).argmax(1) != m).mean())
        err['copeland'].append((tab['copeland'][pat] != m).mean())
        err['copeland_J'].append((tab['copeland_J'][pat] != m).mean())
        err['mfas'].append((tab['mfas'][pat] != m).mean())
        err['margin'].append((margin_winner(Phi, K, sc.M) != m).mean())
        L = np.stack([logpdf(x, sc.levels[j], sc.skews[j]) for j in range(sc.M)], 1)
        err['bayes'].append((L.argmax(1) != m).mean())
    return pi_hat, {k: (float(np.mean(v)), float(np.max(v))) for k, v in err.items()}


SCENARIOS = [
    ('M=3 рознесені, однакові форми', Scenario([0.0, 2.0, 4.0], [1.0] * 3), 3),
    ('M=3 помірні, різні форми', Scenario([0.0, 1.5, 3.0], [0.2, 1.0, 1.8]), 3),
    ('M=4 помірні, різні форми', Scenario([0.0, 1.5, 3.0, 4.5], [0.2, 1.6, 0.4, 1.8]), 3),
    ('M=5 близькі, різні форми (режим P2)',
     Scenario([0.0, 0.04, 1.28, 1.39, 1.45], [0.05, 1.83, 1.36, 0.39, 1.39]), 3),
    ('M=5 дуже близькі, різні форми',
     Scenario([0.0, 0.1, 0.2, 0.3, 0.4], [0.1, 1.9, 0.3, 1.5, 0.8]), 3),
]

if __name__ == '__main__':
    out = {}
    ALPHA = 0.65
    print(f'PATP alpha={ALPHA}; похибка = середня по класах (у дужках — найгіршого класу)\n')
    hdr = f'{"сценарій":>38}{"pi_hat":>8}' + ''.join(
        f'{k:>12}' for k in ('bayes', 'pooled', 'copeland', 'margin', 'copeland_J', 'mfas'))
    print(hdr)
    for name, sc, s in SCENARIOS:
        pis, res = [], {}
        for i in range(3):
            p, e = evaluate(sc, ALPHA, s, seed=SEED + 77 * i)
            pis.append(p)
            for k, v in e.items():
                res.setdefault(k, []).append(v[0])
        line = f'{name[:38]:>38}{np.mean(pis):>8.4f}'
        for k in ('bayes', 'pooled', 'copeland', 'margin', 'copeland_J', 'mfas'):
            line += f'{np.mean(res[k]):>12.4f}'
        print(line)
        out[name] = {'pi_hat': float(np.mean(pis)),
                     **{k: float(np.mean(v)) for k, v in res.items()}}

    print('\n--- діагностика: чи передбачає pi_hat програш попарної схеми? ---')
    print(f'{"сценарій":>38}{"pi_hat":>9}{"copeland-pooled":>18}')
    xs, ys = [], []
    for name in out:
        d = out[name]['copeland'] - out[name]['pooled']
        xs.append(out[name]['pi_hat'])
        ys.append(d)
        print(f'{name[:38]:>38}{out[name]["pi_hat"]:>9.4f}{d:>+18.4f}')
    print(f'\nкореляція Пірсона pi_hat <-> (copeland - pooled): {np.corrcoef(xs, ys)[0,1]:+.3f}')

    print('\n--- випадкові конфігурації: гетероскедастичність як діагностика ---')
    rng = np.random.default_rng(5)
    het_l, gain_l = [], []
    for _ in range(14):
        M = int(rng.integers(3, 6))
        lv = np.sort(rng.uniform(0, 3, M)); lv -= lv[0]
        sc = Scenario(lv, rng.uniform(0.0, 1.9, M))
        a = float(rng.uniform(0.2, 0.95))
        try:
            _, e = evaluate(sc, a, 3, n_fit=120_000, n_eval=40_000)
        except np.linalg.LinAlgError:
            continue
        mus, Cs, _, _ = fit(sc, a, 3, 120_000, np.random.default_rng(1))
        Cb = Cs.mean(0)
        het_l.append(float(np.mean([np.linalg.norm(C - Cb) for C in Cs])
                           / np.linalg.norm(Cb)))
        gain_l.append(e['pooled'][0] - e['copeland'][0])
    het_l, gain_l = np.array(het_l), np.array(gain_l)
    print(f'copeland кращий у {(gain_l > 0).sum()}/{len(gain_l)}; '
          f'медіанний виграш {np.median(gain_l):+.4f}')
    print(f'кор(гетероскедастичність, виграш copeland) = '
          f'{np.corrcoef(het_l, gain_l)[0, 1]:+.3f}')
    out['random_sweep'] = {'n': int(len(gain_l)),
                           'copeland_wins': int((gain_l > 0).sum()),
                           'median_gain': float(np.median(gain_l)),
                           'corr_het_gain': float(np.corrcoef(het_l, gain_l)[0, 1])}

    json.dump(out, open('verification/results_p5.json', 'w'), indent=1)
    print('Записано verification/results_p5.json')
