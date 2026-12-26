#!/usr/bin/env python3
"""Рисунки статті С1.

Рис. 1 -- частота нерозв'язаних подій (немає переможця Кондорсе) проти степеня s:
          (а) розподіл по конфігураціях (30 на кожне M, двосідове середнє), symlog по y;
          (б) частка конфігурацій понад 1% і, надбудовою, частка тих, де турнір
              нетранзитивний, але переможець Кондорсе є.
Рис. 2 -- залежність від числа спостережень N на одне рішення.

Джерела (заморожені, спільні з листом): verification/results_v3_gap_vs_s_M.json,
results_v3_gap_vs_s_M_repro.json, results_v10_N.json.
Стиль і обчислення -- ті самі, що в paper_spl/make_figs.py; змінено лише мову
підписів і компонування панелей.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VERIF = ROOT / 'verification'
FIGS = ROOT / 'paper_c1' / 'figs'
# --en: the English edition of C1 (paper_c1_en), same data, English labels.
EN = '--en' in sys.argv
if EN:
    FIGS = ROOT / 'paper_c1_en' / 'figs'
T = {k: (en if EN else uk) for k, uk, en in [
    ('deg', 'степінь $s$', 'degree $s$'),
    ('fail', 'частота нерозв’язаних подій', 'undecided rate'),
    ('zero', 'точно 0', 'exactly 0'),
    ('a', '(а)', '(a)'), ('b', '(б)', '(b)'),
    ('frac', 'частка конфігурацій понад 1 %', 'share of configurations above 1 %'),
    ('legend', 'суцільний: P(відмова)>1%;  сума: P(цикл)>1%',
     'solid: P(undecided)>1%;  total: P(cycle)>1%'),
    ('none', 'немає', 'none'),
    ('median', 'медіана', 'median'), ('worst', 'найважчий сценарій', 'hardest scenario'),
    ('N', 'число спостережень $N$ на одне рішення', 'observations $N$ per decision')]}
# Journal of Classification prints figures at most 4.8 in wide and asks that lettering stay
# legible at that size: the English edition draws them at print size (Figure 1 with the
# panels stacked) and is included in the text without scaling.
FS = {k: (en if EN else uk) for k, uk, en in [
    ('base', 8, 9), ('tick', 7, 8), ('leg_a', 6.5, 8), ('zero', 6, 7.5),
    ('leg_b', 6, 8), ('note', 5.0, 7.5), ('none', 5.5, 7.5), ('title', 8, 9),
    ('ylab2', 7, 9), ('leg2', 6, 8), ('ytop_b', 1.16, 1.3)]}

sys.path.insert(0, str(ROOT / 'study'))
from gap_avg import two_seed_average  # noqa: E402

d = json.loads((VERIF / 'results_v3_gap_vs_s_M.json').read_text())
r = json.loads((VERIF / 'results_v3_gap_vs_s_M_repro.json').read_text())
n10 = json.loads((VERIF / 'results_v10_N.json').read_text())

S = [1, 2, 3, 4, 5, 6]
MS = ['3', '4', '5', '6']
NS = [1, 2, 4, 8, 16, 32]

# Same function study/make_tex_c1.py calls for the manuscript's own macros -- see
# study/gap_avg.py. Keeping this computation import-safe (no matplotlib side
# effects) lets tests compare the two arrays directly.
gap = {M: two_seed_average(d, r, M, 'gap') for M in MS}
cyc = {M: two_seed_average(d, r, M, 'cycle') for M in MS}


def main() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Type 3 шрифти відхиляють автоматичні перевірки видань; 42 = TrueType.
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42

    FIGS.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({'font.size': FS['base'], 'font.family': 'serif', 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick']})
    colors = {'3': '#1f77b4', '4': '#ff7f0e', '5': '#2ca02c', '6': '#d62728'}

    # ------------------------------------------------------------------ Рис. 1
    if EN:
        fig, (ax, ax1) = plt.subplots(2, 1, figsize=(4.8, 5.4), dpi=300)
    else:
        fig, (ax, ax1) = plt.subplots(1, 2, figsize=(6.5, 2.45), dpi=300)

    # (а) розподіл по конфігураціях
    off = {'3': -0.27, '4': -0.09, '5': 0.09, '6': 0.27}
    rng = np.random.default_rng(0)
    lin = 1e-4
    for M in MS:
        g = gap[M]
        for j, s in enumerate(S):
            x = s + off[M] + rng.uniform(-0.05, 0.05, len(g))
            ax.scatter(x, np.maximum(g[:, j], 0), s=3.5, color=colors[M], alpha=0.6,
                       lw=0, rasterized=True, label=f'$M={M}$' if j == 1 else None)
            ax.plot([s + off[M] - 0.09, s + off[M] + 0.09],
                    [np.median(g[:, j])] * 2, color='k', lw=0.9)
    ax.set_yscale('symlog', linthresh=lin, linscale=0.4)
    ax.set_ylim(-lin * 0.45, 1.6 if EN else 0.45)
    ax.set_yticks([0, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_yticklabels(['0', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$'])
    ax.axhline(0.01, color='0.6', lw=0.5, ls=':')
    ax.set_xticks(S)
    ax.set_xlim(0.6, 6.5)
    ax.set_xlabel(T['deg'])
    ax.set_ylabel(T['fail'])
    ax.text(1.0, 3.5e-4, T['zero'], ha='center', va='bottom', fontsize=FS['zero'], color='0.35')
    ax.legend(frameon=False, fontsize=FS['leg_a'], loc='upper right', ncol=4, columnspacing=0.7,
              handletextpad=0.15, borderaxespad=0.3, markerscale=1.8)
    ax.set_title(T['a'], loc='left', fontsize=FS['title'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # (б) частка конфігурацій понад 1%.
    # s дискретний -> стовпчики, не лінії. Оскільки {P(відмова)>1%} вкладена в
    # {P(цикл)>1%} (бо P(цикл) >= P(відмова) поконфігураційно), стовпчик чесно
    # розкладається: суцільний низ -- нерозв'язані події, штрихований верх -- ті
    # конфігурації, де турнір нетранзитивний, але переможець Кондорсе є.
    w = 0.2
    for t, M in enumerate(MS):
        fg = (gap[M] > 0.01).mean(0)
        fc = (cyc[M] > 0.01).mean(0)
        xs = np.arange(len(S)) + (t - 1.5) * w
        ax1.bar(xs, fg, width=w * 0.92, color=colors[M], lw=0, label=f'$M={M}$')
        ax1.bar(xs, np.maximum(fc - fg, 0), width=w * 0.92, bottom=fg,
                color=colors[M], alpha=0.28, lw=0.4, edgecolor=colors[M], hatch='///')
    ax1.set_xticks(np.arange(len(S)))
    ax1.set_xticklabels([str(v) for v in S])
    ax1.set_ylim(0, FS['ytop_b'])
    ax1.set_xlabel(T['deg'])
    ax1.set_ylabel(T['frac'])
    ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    h, l = ax1.get_legend_handles_labels()
    ax1.legend(h, l, frameon=False, fontsize=FS['leg_b'], loc='upper left', ncol=4,
               columnspacing=0.7, handlelength=1.0, handletextpad=0.3,
               borderaxespad=0.15)
    ax1.text(0.015, 0.855 if not EN else 0.8, T['legend'],
             transform=ax1.transAxes, fontsize=FS['note'], color='0.3')
    ax1.text(0, 0.022, T['none'], ha='center', va='bottom', fontsize=FS['none'], color='0.45')
    ax1.set_title(T['b'], loc='left', fontsize=FS['title'])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / 'fig1_fail_vs_s_M.pdf')

    # ------------------------------------------------------------------ Рис. 2
    fig, ax2 = plt.subplots(figsize=(3.7, 2.2), dpi=300)
    arr = np.array([[row[str(k)] for k in NS] for row in n10['sweep']])
    for row in arr:
        ax2.plot(NS, np.maximum(row, 1e-5), '-', color='0.78', lw=0.4, alpha=0.8)
    ax2.plot(NS, np.median(arr, 0), '-o', color='#d62728', ms=3, lw=1.3, label=T['median'])
    ax2.plot(NS, [max(n10['worst'][str(k)], 1e-5) for k in NS], '-s', color='k',
             ms=2.5, lw=1.0, label=T['worst'])
    ax2.set_xscale('log', base=2)
    ax2.set_yscale('log')
    ax2.set_xticks(NS)
    ax2.set_xticklabels([str(k) for k in NS])
    ax2.set_ylim(1e-4, 0.3)
    ax2.set_xlabel(T['N'])
    ax2.set_ylabel(T['fail'], fontsize=FS['ylab2'])
    ax2.axhline(0.01, color='0.6', lw=0.5, ls=':')
    ax2.legend(frameon=False, fontsize=FS['leg2'], loc='lower left', handlelength=1.3,
               borderaxespad=0.2, labelspacing=0.15)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    fig.tight_layout(pad=0.25)
    fig.savefig(FIGS / 'fig2_fail_vs_N.pdf')
    print('saved fig1_fail_vs_s_M.pdf, fig2_fail_vs_N.pdf')


if __name__ == '__main__':
    main()
