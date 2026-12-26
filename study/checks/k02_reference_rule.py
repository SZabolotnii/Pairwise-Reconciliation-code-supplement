#!/usr/bin/env python3
"""K2 (paper C1). The predecessor's reference-hypothesis rule against the completions.

The rule accepts argmax_m g_m(x) with g_r = 0 and g_m = Lambda_rm for one reference r. The
protocol, configurations, sample sizes and the order of random draws are those of
verification/v8_table1.py, so the errors of lin, pooled and Copeland must reproduce the
frozen results_v8_table1.json; the coupling and Bayes errors are read from that file.

Registered in study/CHECKS.md (section C1, K2) before this file was written.
Usage: python3 study/checks/k02_reference_rule.py [--jobs 4]"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import binomtest

from _common import STUDY, write_result

ROOT = STUDY.parent
sys.path.insert(0, str(ROOT / "verification"))
from p2_intransitivity import Scenario, pairwise_rules  # noqa: E402

SEED = 20260817
S, N_WHITEN, N_MOM, N_EV = 3, 60_000, 100_000, 120_000
N_CONTROL = 5
FROZEN = ROOT / "verification" / "results_v8_table1.json"


def phi(x: np.ndarray) -> np.ndarray:
    return np.stack([x**i for i in range(1, S + 1)], 1)


def duels(Phi: np.ndarray, K: dict, M: int) -> np.ndarray:
    """L[:, m, n] = Lambda_mn(x): positive iff n beats m; antisymmetric in (m, n)."""
    L = np.zeros((len(Phi), M, M))
    for (m, n), (k, c, _) in K.items():
        L[:, m, n] = (Phi - c) @ k
        L[:, n, m] = -L[:, m, n]
    return L


def reference_labels(L: np.ndarray) -> np.ndarray:
    """Column r: the label of the rule with reference r, argmax_m Lambda_rm (Lambda_rr = 0)."""
    return L.argmax(2)


def evaluate(row: dict) -> dict:
    sc, M, rng = Scenario(row["levels"], row["skews"]), row["M"], np.random.default_rng(SEED)
    P = phi(np.concatenate([sc.sample(m, N_WHITEN // M, rng) for m in range(M)]))
    mean = P.mean(0)
    w, V = np.linalg.eigh(np.cov(P, rowvar=False, ddof=1))
    W = V @ np.diag(np.maximum(w, 1e-300) ** -0.5) @ V.T
    mus, Cs = [], []
    for m in range(M):
        Q = (phi(sc.sample(m, N_MOM, rng)) - mean) @ W
        mus.append(Q.mean(0))
        Cs.append(np.cov(Q, rowvar=False, ddof=1))
    mus, Cs = np.array(mus), np.array(Cs)
    K = pairwise_rules(mus, Cs)
    J = np.ones((M, M))
    for (m, n), (k, _, _) in K.items():
        J[m, n] = J[n, m] = k @ (mus[n] - mus[m])
    a = np.array([sc.sample(m, N_MOM, np.random.default_rng(SEED + 1 + m)).mean() for m in range(M)])
    Cbar = Cs.mean(0)
    A = np.linalg.solve(Cbar, mus.T).T
    b = -0.5 * np.einsum("ms,ms->m", A, mus)
    K_common = pairwise_rules(mus, np.repeat(Cbar[None], M, 0))

    acc = {k: [] for k in ("lin", "pooled", "cop", "ref", "overrule", "decided", "disagree")}
    control = 0
    for m in range(M):
        x = sc.sample(m, N_EV, rng)
        Phi = (phi(x) - mean) @ W
        L = duels(Phi, K, M)
        wins = (L > 0).sum(1)                       # duels won by n: Lambda_mn > 0
        margin = (L / np.sqrt(J)).sum(1)
        cop = np.where(wins == wins.max(1, keepdims=True), margin, -np.inf).argmax(1)
        decided = (wins == M - 1).any(1)
        ref = reference_labels(L)
        pooled = (Phi @ A.T + b).argmax(1)
        acc["lin"].append((np.abs(x[:, None] - a).argmin(1) != m).mean())
        acc["pooled"].append((pooled != m).mean())
        acc["cop"].append((cop != m).mean())
        acc["ref"].append((ref != m).mean(0))
        acc["overrule"].append((ref[decided] != wins.argmax(1)[decided, None]).mean(0))
        acc["decided"].append(decided.mean())
        acc["disagree"].append((ref != ref[:, :1]).any(1).mean())
        if row["idx"] < N_CONTROL:
            control += int((reference_labels(duels(Phi, K_common, M)) != pooled[:, None]).sum())
    out = {k: np.mean(v, 0).tolist() for k, v in acc.items()}
    return {"idx": row["idx"], "M": M, "control_mismatch": control, **out}


def paired(e: np.ndarray, other: np.ndarray) -> dict:
    d = e - other
    wins, losses = int((d < 0).sum()), int((d > 0).sum())
    return {"median_diff_pp": float(100 * np.median(d)), "reference_better": wins,
            "reference_worse": losses, "sign_test_p": float(binomtest(wins, wins + losses).pvalue)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    frozen = json.loads(FROZEN.read_text())
    with ThreadPoolExecutor(ap.parse_args().jobs) as ex:
        rows = list(ex.map(evaluate, frozen))
    worst = max(abs(r[k] - f[g]) for r, f in zip(rows, frozen)
                for k, g in (("lin", "lin"), ("pooled", "pooled"), ("cop", "cop_margin")))
    control = sum(r["control_mismatch"] for r in rows)
    e1 = np.array([r["ref"][0] for r in rows])
    f = {k: np.array([x[k] for x in frozen]) for k in ("lin", "pooled", "coupling", "cop_margin", "bayes")}

    def summary(ix) -> dict:
        ix = np.asarray(ix)
        sub = [rows[i] for i in ix]
        return {"n": len(ix),
                "median_error": {"reference_1": float(np.median(e1[ix])),
                                 "reference_mean": float(np.median([np.mean(r["ref"]) for r in sub])),
                                 "reference_best": float(np.median([min(r["ref"]) for r in sub])),
                                 "reference_worst": float(np.median([max(r["ref"]) for r in sub])),
                                 **{k: float(np.median(v[ix])) for k, v in f.items()}},
                "reference_1_vs": {k: paired(e1[ix], f[k][ix]) for k in ("cop_margin", "coupling", "pooled", "lin")},
                "reference_mean_vs_cop": paired(np.array([np.mean(r["ref"]) for r in sub]), f["cop_margin"][ix]),
                "reference_best_vs_cop": paired(np.array([min(r["ref"]) for r in sub]), f["cop_margin"][ix]),
                "overrule_1": {"median": float(np.median([r["overrule"][0] for r in sub])),
                               "max": float(max(r["overrule"][0] for r in sub))},
                "overrule_mean_median": float(np.median([np.mean(r["overrule"]) for r in sub])),
                "disagree": {"median": float(np.median([r["disagree"] for r in sub])),
                             "max": float(max(r["disagree"] for r in sub))},
                "error_spread_pp": {"median": float(100 * np.median([max(r["ref"]) - min(r["ref"]) for r in sub])),
                                    "max": float(100 * max(max(r["ref"]) - min(r["ref"]) for r in sub))}}

    Ms = np.array([r["M"] for r in rows])
    valid = worst <= 1e-12 and control == 0
    res = {"all": summary(range(len(rows))),
           "by_M": {str(M): summary(np.flatnonzero(Ms == M)) for M in sorted(set(Ms.tolist()))}}
    write_result("k02", {"seed_panel": SEED, "s": S, "n_mom": N_MOM, "n_ev": N_EV, "n_configs": len(rows),
                         "replication_max_abs_diff": worst, "control_mismatches": control, "valid": valid,
                         "summary": res, "rows": rows,
                         "resampling_unit": "configuration (120); comparisons paired by configuration"})
    print(json.dumps(res["all"], indent=1), f"\nreplication max|diff| {worst:.2e}, control mismatches {control}, valid {valid}")
    for M, v in res["by_M"].items():
        print(M, v["median_error"]["reference_1"], v["median_error"]["cop_margin"], v["reference_1_vs"]["cop_margin"])


if __name__ == "__main__":
    main()
