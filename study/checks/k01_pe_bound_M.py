#!/usr/bin/env python3
"""K1 (paper C1, Theorem 5). Empirical true-candidate exclusion with equal budgets
eps_mn = eps/(M-1), on the 120 SPL configurations, s = 3. Moments are estimated:
this is a plug-in coverage diagnostic, not a finite-training guarantee or the
error rate of an implemented single-label aggregator.

Registered in study/CHECKS.md (section C1) before this file was written."""
from __future__ import annotations

import numpy as np

from _common import SEED, write_result
from mcp import basis, rules, scenarios
from mcp.pe_bound import any_duel_lost

EPS_LIST = [0.05, 0.10]
S = 3
N_MOM, N_EV, N_WHITEN = 100_000, 100_000, 60_000


def cell(cfg, eps_list=EPS_LIST, n_mom=N_MOM, n_ev=N_EV, n_whiten=N_WHITEN) -> list[dict]:
    cols = basis.classical(S)
    rng = np.random.default_rng(SEED + cfg.index)
    wh = scenarios.Whitener(cols, cfg, n_whiten, rng)
    mus, Cs = scenarios.class_moments(cfg, wh, n_mom, rng)
    pw = rules.pairwise_directions(mus, Cs)
    rows = []
    for m in range(cfg.M):
        Phi = wh(cfg.sample(m, n_ev, rng))
        for eps in eps_list:
            p_split = float(any_duel_lost(Phi, pw, m, eps / (cfg.M - 1)).mean())
            p_unsplit = float(any_duel_lost(Phi, pw, m, eps).mean())
            rows.append({"config": cfg.index, "M": cfg.M, "eps": eps, "m": m,
                         "p_emp_split": p_split, "p_emp_unsplit": p_unsplit,
                         "ratio": p_split / eps,
                         "se_mc": float(np.sqrt(eps * (1 - eps) / n_ev))})
    return rows


def main() -> None:
    rows = []
    for cfg in scenarios.configs():
        rows += cell(cfg)
    violations = [r for r in rows if r["p_emp_split"] > r["eps"] + 3 * r["se_mc"]]
    summary = {}
    for eps in EPS_LIST:
        summary[str(eps)] = {}
        for M in sorted({r["M"] for r in rows}):
            sub = [r for r in rows if r["eps"] == eps and r["M"] == M]
            summary[str(eps)][str(M)] = {
                "n": len(sub),
                "median_ratio": float(np.median([r["ratio"] for r in sub])),
                "max_ratio": float(max(r["ratio"] for r in sub)),
                "median_p_unsplit": float(np.median([r["p_emp_unsplit"] for r in sub]))}
    write_result("k01", {"eps_list": EPS_LIST, "s": S, "n_mom": N_MOM, "n_ev": N_EV,
                         "n_configs": scenarios.N_CONFIGS, "rows": rows,
                         "violations": violations, "summary": summary,
                         "PASS": len(violations) == 0,
                         "resampling_unit": "configuration (120); independent MC draws within"})
    print("K1 PASS" if not violations else f"K1 FAIL: {len(violations)} violations")


if __name__ == "__main__":
    main()
