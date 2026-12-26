#!/usr/bin/env python3
"""Generate paper_tsp/generated/{numbers,table1,table2,table3}.tex from study/results.

Same contract as the Letter's make_tex.py (now in ../Ku-MPFD): every number that appears in the TSP
manuscript is emitted here from a frozen results/*.json, and re-running build() must
reproduce the committed files byte for byte (checked by verify_reported_values.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY / "checks"))
sys.path.insert(0, str(STUDY))
from _common import load_result  # noqa: E402


def sci_literal(value: float) -> str:
    """One-significant-digit LaTeX scientific literal, e.g. 8.95e-16 -> '9\\times 10^{-16}'.
    (Was imported from the Letter's make_tex.py until the Letter moved to ../Ku-MPFD.)"""
    mantissa, exp = f"{value:.0e}".split("e")
    return f"{mantissa}\\times 10^{{{int(exp)}}}"

OUT = STUDY.parent / "paper_tsp" / "generated"
GENERATED_FILES = ("numbers.tex", "table1.tex", "table2.tex", "table3.tex")

RULES = ["lin", "pooled", "qda", "coupling", "cop_margin", "posterior", "bayes"]
RULE_LABEL = {"lin": r"linear $s=1$", "pooled": "pooled metric", "qda": "QDA in features",
              "coupling": "pairwise coupling", "cop_margin": "Copeland",
              "posterior": r"\textbf{posterior projection}", "bayes": "Bayes oracle"}
CWRU_RULES = ["lin", "pooled", "qda", "cop_margin", "posterior"]


def cmd(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


COND_LIMIT = 1e6  # the manuscript's protocol ceiling (mcp.projection.COND_LIMIT); a gate, not an observation


def _assert_conditioning(c03: dict, c17: dict) -> None:
    """No quoted number may come from a normal system with cond(F) > COND_LIMIT
    (main.tex, Design). Every printed cell of C3 and C17 carries its own cond field;
    the whitened systems of C8/C18 are checked in their own tests."""
    worst = max([r["cond"] for r in c03["rows"]]
                + [c["cond_pairwise_max"] for c in c17["cells"]]
                + [c["cond_mary"] for c in c17["cells"]])
    if not worst <= COND_LIMIT:
        raise SystemExit(f"conditioning gate: cond {worst:.3e} exceeds {COND_LIMIT:.0e}; "
                         "the manuscript promises no such number is quoted")


def numbers() -> list[str]:
    c01, c02, c03 = load_result("c01"), load_result("c02"), load_result("c03")
    c04, c05, c06 = load_result("c04"), load_result("c05"), load_result("c06")
    c07, c08, c09 = load_result("c07"), load_result("c08"), load_result("c09")
    c14, c15, c16 = load_result("c14"), load_result("c15"), load_result("c16")
    c17, c18 = load_result("c17"), load_result("c18")
    _assert_conditioning(c03, c17)
    L = []

    # --- section 2: the characterisation and its checks
    L += [cmd("ConeCells", c01["n_cells"]),
          cmd("ConeLambdas", len({r["lambda"] for r in c01["rows"]})),
          cmd("ConeMaxDk", sci_literal(c01["max_abs_dk"])),
          cmd("ConeMaxGram", sci_literal(c01["max_abs_dGram"])),
          cmd("ConeWorstCos", sci_literal(c01["worst_one_minus_cos"]))]
    lap = c02["series"]["laplace|lambda=0.5"]
    asym = c02["series"]["A2L|lambda=0.5"]
    L += [cmd("CtwoSlopeSym", f"{lap['tail_slope_loglog']:.2f}"),
          cmd("CtwoSlopeAsym", f"{asym['tail_slope_loglog']:.2f}"),
          cmd("CtwoFinalSym", sci_literal(lap["diffs"][-1])),
          cmd("CtwoFinalAsym", sci_literal(asym["diffs"][-1])),
          cmd("CtwoDeltaSmall", f"{c02['deltas'][-1]}")]
    L += [cmd("CthreeWorstCos", sci_literal(c03["worst_one_minus_cos"])),
          cmd("CthreeWorstValue", sci_literal(c03["worst_rel_value_gap"])),
          # the fixed-point iteration count behind "converges in at most N steps"
          cmd("CthreeMaxIter", f"{max(r['iterations'] for r in c03['rows'])}")]
    # C3b (revision): the scan over lambda on the C3 cells and on Reviewer 2's example
    c03b = load_result("c03b")
    if c03b["cells"]["max_local_minima"] != 1:
        raise SystemExit("c03b: the text says 'a single local minimum along the curve' in every cell")
    L += [cmd("CthreebCells", len(c03b["cells"]["rows"])),
          cmd("CthreebGrid", f"{c03b['grid_size']:,}".replace(",", r"\,"))]
    ex = c03b["reviewer_example"]["by_r"]["PE (r=2/3)"]
    if not (ex["lambda_fixed_point_from_half"] == 0.5 and len(ex["fixed_points_lambda"]) == 3):
        raise SystemExit("c03b: the example text assumes three fixed points and a stall at 1/2")
    L += [cmd("CthreebExVhalf", f"{ex['V_fixed_point_from_half']:.3f}"),
          cmd("CthreebExVeOne", f"{ex['V_at_e1']:.3f}"),
          cmd("CthreebExVmin", f"{ex['V_min']:.3f}"),
          cmd("CthreebExLam", f"{ex['lambda_min']:.3f}"),
          cmd("CthreebExLamHi", f"{1 - ex['lambda_min']:.3f}")]
    drone = {r["criterion"]: r for r in c03["rows"]
             if r["pair"].startswith("TP4") and r["dict"] == "classical(3)"}
    L += [cmd("lamYuDrone", f"{drone['YU (r=1)']['lambda_fixed_point']:.3f}"),
          cmd("lamPeDrone", f"{drone['PE (r=2/3)']['lambda_fixed_point']:.3f}"),
          cmd("sigRatioDrone", f"{drone['KU1 (r=2)']['sigma_ratio']:.2f}")]
    a2l = {r["criterion"]: r for r in c03["rows"]
           if r["pair"].startswith("TP3 A2L") and r["dict"] == "classical(3)"}
    L += [cmd("lamYuAtwoL", f"{a2l['YU (r=1)']['lambda_fixed_point']:.3f}"),
          cmd("sigRatioAtwoL", f"{a2l['KU1 (r=2)']['sigma_ratio']:.2f}")]
    pa, pb = c04["part_a"], c04["part_b"]
    L += [cmd("CfourCells", pa["n_cells"]), cmd("CfourInadmissible", pa["n_inadmissible"]),
          cmd("CfourJoneFour", f"{pb['series']['1.0']['J'][3]:.3f}"),
          cmd("CfourJoneTwelve", f"{pb['series']['1.0']['J'][-1]:.0f}"),
          cmd("CfourJhalfTwelve", f"{pb['series']['0.5']['J'][-1]:.4f}"),
          cmd("CfourCeilHalf", f"{pb['series']['0.5']['ceiling']:.4f}"),
          cmd("CfourCeilZero", f"{pb['series']['0.0']['ceiling']:.4f}"),
          cmd("CfourGrowth", sci_literal(pb["growth_J1_12_over_4"]))]
    tp1, tp2 = c05["pairs"]["TP1 gaussian vs laplace"], c05["pairs"]["TP2 laplace shift 0.5"]
    L += [cmd("CfiveShapeStart", f"{tp1['sequence'][3]:.4f}"),
          cmd("CfiveShapeEnd", f"{tp1['sequence'][-1]:.4f}"),
          cmd("CfiveLocStart", f"{tp2['sequence'][0]:.4f}"),
          cmd("CfiveLocEnd", f"{tp2['sequence'][-1]:.4f}"),
          cmd("CfiveThresholdGap", sci_literal(tp2["threshold_rule_disagreement"]))]

    # --- section 3: the M-ary rule
    L += [cmd("CsixWorstCos", sci_literal(max(c06["worst_one_minus_cos"], 1e-17))),
          cmd("CsixWorstScale", sci_literal(c06["worst_rel_scale_error"]))]
    rows7 = {r["s"]: r for r in c07["rows"]}
    L += [cmd("CsevenRecallLin", f"{rows7[1]['middle_recall']['posterior']:.4f}"),
          cmd("CsevenRecallQuad", f"{rows7[2]['middle_recall']['posterior']:.4f}"),
          cmd("CsevenRecallQda", f"{rows7[1]['middle_recall']['qda']:.4f}"),
          cmd("CsevenRecallBayes", f"{rows7[1]['middle_recall']['bayes']:.4f}"),
          cmd("CsevenErrLin", f"{rows7[1]['error']['posterior']:.4f}"),
          cmd("CsevenErrQuad", f"{rows7[2]['error']['posterior']:.4f}"),
          cmd("CsevenErrBayes", f"{rows7[1]['error']['bayes']:.4f}")]
    import numpy as np
    by_s8 = {s: [r for r in c08["rows"] if r["s"] == s] for s in (1, 6)}
    L += [cmd("CeightCells", c08["n_cells"]), cmd("CeightConstant", int(c08["constant"])),
          cmd("CeightViolations", len(c08["violations"])),
          cmd("CeightMaxRatio", f"{c08['max_ratio_excess_over_bound']:.3f}"),
          cmd("CeightExcessOne", f"{np.median([r['excess'] for r in by_s8[1]]):.4f}"),
          cmd("CeightBoundOne", f"{np.median([r['bound'] for r in by_s8[1]]):.4f}"),
          cmd("CeightExcessSix", f"{np.median([r['excess'] for r in by_s8[6]]):.4f}"),
          cmd("CeightBoundSix", f"{np.median([r['bound'] for r in by_s8[6]]):.4f}")]
    L += [cmd("CnineCells", c09["n_cells"]),
          cmd("CnineFracOne", f"{c09['median_fraction_by_s']['1']:.3f}"),
          cmd("CnineFracSix", f"{c09['median_fraction_by_s']['6']:.3f}")]

    # --- sections 5 and 6: regimes and the M-ary panel
    aepd = [r for r in c14["rows"] if r["pair"].startswith("TP3") and r["N"] >= 32]
    dr = {r["N"]: r for r in c14["rows"] if r["pair"].startswith("TP4")}
    L += [cmd("CfourteenAepdMax", f"{max(r['abs_error'] for r in aepd):.4f}"),
          cmd("CfourteenBlocks", f"{c14['n_blocks_per_class']:,}".replace(",", r"\,")),
          cmd("CfourteenDroneMc", f"{dr[128]['pe_mc_equalized']:.4f}"),
          cmd("CfourteenDronePhi", f"{dr[128]['pe_gaussian']:.4f}"),
          cmd("CfourteenDroneCantelli", f"{dr[128]['cantelli_bound']:.3f}")]
    c15rows = {(r["pair"], r["N"]): r for r in c15["rows"]}
    lo32 = c15rows[("TP4 drone vs pult", 32)]["members"]["lambda=1/2 (KU1)"]
    hi128 = c15rows[("TP4 drone vs pult", 128)]["members"]["lambda=1/2 (KU1)"]
    L += [cmd("CfifteenReps", c15["R"]),
          cmd("CfifteenDroneThirtyTwo", f"{-lo32['paired_diff_vs_yu']:.4f}"),
          cmd("CfifteenDroneThirtyTwoLo", f"{-lo32['ci_hi']:.4f}"),
          cmd("CfifteenDroneThirtyTwoHi", f"{-lo32['ci_lo']:.4f}"),
          cmd("CfifteenDroneOneTwentyEight", f"{hi128['paired_diff_vs_yu']:.4f}"),
          cmd("CfifteenDroneOneTwentyEightLo", f"{hi128['ci_lo']:.4f}"),
          cmd("CfifteenDroneOneTwentyEightHi", f"{hi128['ci_hi']:.4f}")]
    cross = c15["crossover_TP4"]["rows"]
    last_pos = max(r["N"] for r in cross if r["diff_yu_minus_ku1"] > 0)
    first_neg = min(r["N"] for r in cross if r["diff_yu_minus_ku1"] < 0)
    L += [cmd("crossoverLow", last_pos), cmd("crossoverHigh", first_neg)]
    # C15b (revision): equalised vs likelihood-ratio threshold; error-minimising thresholds
    c15b = load_result("c15b")
    ber = c15b["bernoulli"]
    brow = {r["N"]: r for r in ber["rows"]}
    L += [cmd("CfifteenbPzero", f"{ber['p0']}"), cmd("CfifteenbPone", f"{ber['p1']}"),
          cmd("CfifteenbThrEq", f"{ber['threshold_equalised']}"),
          cmd("CfifteenbThrLR", f"{ber['threshold_likelihood_ratio']:.3f}"),
          cmd("CfifteenbRatioMid", f"{brow[128]['ratio']:.1f}"),
          cmd("CfifteenbRatioBig", sci_literal(brow[1024]["ratio"])),
          cmd("CfifteenbMaxN", max(brow))]
    opt = {r["N"]: r for r in c15b["tp4"]["optimal_threshold"]}
    (lo_b, hi_b), = c15b["tp4"]["sign_change_optimal"]
    L += [cmd("crossoverbLow", lo_b), cmd("crossoverbHigh", hi_b),
          cmd("CfifteenbReps", c15b["tp4"]["R"]),
          cmd("CfifteenbCal", f"{c15b['tp4']['n_cal_blocks']:,}".replace(",", r"\,")),
          cmd("CfifteenbOneTwentyEight", f"{opt[128]['diff_yu_minus_ku1']:.4f}"),
          cmd("CfifteenbOneTwentyEightLo", f"{opt[128]['ci_lo']:.4f}"),
          cmd("CfifteenbOneTwentyEightHi", f"{opt[128]['ci_hi']:.4f}")]
    # C20 / C20b (revision): estimated moments
    c20, c20b = load_result("c20"), load_result("c20b")
    if not (c20b["violations_bound"] == 0 and c20b["violations_bracket"] == 0 and c20b["share_reading_holds"]):
        raise SystemExit("c20b: the text says the whitened bounds never failed and were defined at n >= 1e4")
    ser = [s for s in c20b["series"] if "rows" in s]
    r100 = [s["rows"][0] for s in ser]
    big = [r_["share_defined"] for s in ser if s["infinite_fourth_moment"] is None
           for r_ in s["rows"] if r_["n"] >= c20b["n_share"]]
    ratio = [r_["mean_rel_J_bias"] / r_["mean_term_rel"] for r_ in r100]
    eb = [r_["median_err_over_bound"] for s in ser for r_ in s["rows"]]
    tested = [s for s in c20["cells"] if s.get("slope_tested")]
    L += [cmd("CtwentyRawDefined", f"{c20['bound_replicates'] - c20['bound_undefined']:,}".replace(",", r"\,")),
          cmd("CtwentyReps", f"{c20['bound_replicates']:,}".replace(",", r"\,")),
          cmd("CtwentybDefined", f"{c20b['replicates_defined']:,}".replace(",", r"\,")),
          cmd("CtwentybMinShare", f"{min(big):.2f}"),
          cmd("CtwentybErrBoundLo", f"{min(eb):.2f}"), cmd("CtwentybErrBoundHi", f"{max(eb):.2f}"),
          cmd("CtwentybBiasLo", f"{100 * min(r_['mean_rel_J_bias'] for r_ in r100):.0f}"),
          cmd("CtwentybBiasHi", f"{100 * max(r_['mean_rel_J_bias'] for r_ in r100):.0f}"),
          cmd("CtwentybRatioLo", f"{min(ratio):.2f}"), cmd("CtwentybRatioHi", f"{max(ratio):.2f}"),
          cmd("CtwentySlopeIn", sum(s["slope_in_band"] for s in tested)),
          cmd("CtwentySlopeTested", len(tested))]
    # C17b / C18b (revision): no-Condorcet subset; dominance-predicted confusions on CWRU
    c17b, c18b = load_result("c17b"), load_result("c18b")
    sub = [v for v in c17b["by_s"].values() if v["n_configs"]]
    L += [cmd("CseventeenbDisLo", f"{100 * min(v['median_disagreement'] for v in sub):.0f}"),
          cmd("CseventeenbDisHi", f"{100 * max(v['median_disagreement'] for v in sub):.0f}"),
          cmd("CseventeenbPmin", f"{min(v['sign_test_p'] for v in sub):.2f}")]
    low = [c for sp in c18b["splits"] for c in sp["classes"] if c["recall"] < 0.5]
    by = {k: [c for c in low if c["class"] == k] for k in sorted({c["class"] for c in low})}
    if set(by) != {"IR", "Ball"}:
        raise SystemExit("c18b: the text names IR and Ball as the vanishing classes")
    L += [cmd("CeighteenbShare", f"{c18b['match_share']:.3f}"),
          cmd("CeighteenbThr", f"{c18b['threshold_share']:.2f}"),
          cmd("CeighteenbBall", sum(c["match"] for c in by["Ball"])),
          cmd("CeighteenbIR", sum(c["match"] for c in by["IR"])),
          cmd("CeighteenbSplits", len(c18b["splits"]))]

    def margins(cls: str, other: str) -> list[float]:
        return [r["margins"][other] for sp in c18b["splits"] for r in sp["classes"] if r["class"] == cls]

    import statistics
    ior, inor, bnor = margins("IR", "OR"), margins("IR", "Normal"), margins("Ball", "Normal")
    if not max(bnor) < 0:
        raise SystemExit("c18b: the response says Ball's margin against Normal is negative in every split")
    ci = {c: i for i, c in enumerate(c18b["classes"])}
    conf = c18b["mean_confusion"]
    L += [cmd("CeighteenbMarIROR", f"{statistics.median(ior):+.4f}"),
          cmd("CeighteenbMarIRORlo", f"{min(ior):+.4f}"), cmd("CeighteenbMarIRORhi", f"{max(ior):+.4f}"),
          cmd("CeighteenbMarIRNormal", f"{statistics.median(inor):+.4f}"),
          cmd("CeighteenbMarBall", f"{statistics.median(bnor):+.4f}"),
          cmd("CeighteenbMarBallLo", f"{min(bnor):+.4f}"), cmd("CeighteenbMarBallHi", f"{max(bnor):+.4f}"),
          cmd("CeighteenbIRtoNormal", f"{conf[ci['IR']][ci['Normal']]:.2f}"),
          cmd("CeighteenbIRtoOR", f"{conf[ci['IR']][ci['OR']]:.2f}"),
          cmd("CeighteenbBallToNormal", f"{conf[ci['Ball']][ci['Normal']]:.3f}")]
    # how many checks the paper reports and how many missed what was registered (table3 rows)
    outcomes = [_outcome(load_result(key), key) for *_, key in CHECK_ROWS]
    L += [cmd("CchecksTotal", len(outcomes)),
          cmd("CchecksMissed", sum(o is False for o in outcomes))]
    dom = c16["dominance"]
    byN = c16["comparison"]["by_N"]
    L += [cmd("CsixteenDomHold", dom["n_holding"]), cmd("CsixteenDomTotal", dom["n_configs"]),
          cmd("CsixteenDomPct", f"{100 * dom['fraction_holding']:.1f}"),
          cmd("CsixteenAddOne", f"{byN['1']['median_additive']:.4f}"),
          cmd("CsixteenCopOne", f"{byN['1']['median_copeland_yu']:.4f}"),
          cmd("CsixteenAddThirtyTwo", f"{byN['32']['median_additive']:.4f}"),
          cmd("CsixteenCopThirtyTwo", f"{byN['32']['median_copeland_yu']:.4f}"),
          cmd("CsixteenBayesThirtyTwo", f"{byN['32']['median_bayes']:.4f}"),
          cmd("CsixteenWinsEight", byN["8"]["additive_wins"]),
          cmd("CsixteenConfigs", c16["comparison"]["n_configs"])]
    tab = c17["table"]
    s_top = max(int(s) for s in tab)
    fails = [c["fail"] for c in c17["cells"] if c["s"] == 3]
    L += [cmd("CseventeenEquiv", f"{max(v['median_abs_delta'] for v in c17['equivalence_vs_frozen_spl'].values()):.4f}"),
          cmd("CseventeenFailMax", f"{max(fails):.3f}"),
          cmd("CseventeenFailAbove", sum(1 for f in fails if f > 0.01)),
          cmd("CseventeenPostBeatsCop", tab[str(s_top)]["posterior_beats_copeland"]),
          cmd("CseventeenCopBeatsPost", tab[str(s_top)]["n"] - tab[str(s_top)]["posterior_beats_copeland"]),
          cmd("CseventeenPostBeatsPooled", tab[str(s_top)]["posterior_beats_pooled"]),
          cmd("CseventeenPostGap", f"{tab[str(s_top)]['median_gap_to_bayes']['posterior']:.4f}"),
          cmd("CseventeenCopGap", f"{tab[str(s_top)]['median_gap_to_bayes']['cop_margin']:.4f}"),
          cmd("CseventeenPostOne", f"{tab['1']['median_error']['posterior']:.4f}"),
          cmd("CseventeenLinOne", f"{tab['1']['median_error']['lin']:.4f}")]

    # --- real data
    cl = c18["dictionaries"]["classical(3)"]
    mx = c18["dictionaries"]["M({0.75})"]
    L += [cmd("CeighteenGroups", c18["n_groups"]), cmd("CeighteenSplits", cl["n_splits"]),
          cmd("CeighteenWindow", c18["window"]),
          cmd("CeighteenAccPost", f"{cl['accuracy_mean']['posterior']:.3f}"),
          cmd("CeighteenSdPost", f"{cl['accuracy_sd']['posterior']:.3f}"),
          cmd("CeighteenAccCop", f"{cl['accuracy_mean']['cop_margin']:.3f}"),
          cmd("CeighteenSdCop", f"{cl['accuracy_sd']['cop_margin']:.3f}"),
          cmd("CeighteenDiff", f"{-cl['paired_posterior_minus_copeland']:.3f}"),
          cmd("CeighteenWilcoxonP", sci_literal(cl["wilcoxon_p"])),
          cmd("CeighteenDomSplits", cl["dominance_holds_in_splits"]),
          cmd("CeighteenRecallIR", f"{cl['mean_recall_per_class']['posterior'][1]:.3f}"),
          cmd("CeighteenRecallBall", f"{cl['mean_recall_per_class']['posterior'][2]:.3f}"),
          cmd("CeighteenCopRecallBall", f"{cl['mean_recall_per_class']['cop_margin'][2]:.3f}"),
          cmd("CeighteenAccPostMixed", f"{mx['accuracy_mean']['posterior']:.3f}"),
          cmd("CeighteenAccCopMixed", f"{mx['accuracy_mean']['cop_margin']:.3f}")]
    return L


def table1() -> list[str]:
    """Table I: the completions on the 120 SPL configurations."""
    c17 = load_result("c17")
    tab = c17["table"]
    s_list = sorted(int(s) for s in tab)
    out = [r"\begin{tabular}{lccccc}", r"\toprule",
           "rule & " + " & ".join(f"$s={s}$" for s in s_list) + r" \\", r"\midrule"]
    for rule in RULES:
        cells = " & ".join(f"{tab[str(s)]['median_error'][rule]:.4f}" for s in s_list)
        out.append(f"{RULE_LABEL[rule]} & {cells} " + r"\\")
    out += [r"\midrule",
            r"$P(\text{no Condorcet winner})$ & "
            + " & ".join(f"{tab[str(s)]['median_fail']:.4f}" for s in s_list) + r" \\",
            r"\bottomrule", r"\end{tabular}"]
    return out


def table2() -> list[str]:
    """Table II: the CWRU real data set (the radio rows moved to the companion
    applied paper, paper_radap -- see Spec_paper_RADAP.md section 5)."""
    c18 = load_result("c18")
    # transposed in the revision (one column instead of full width): rows = rules
    dnames = ("classical(3)", "M({0.75})")
    out = [r"\begin{tabular}{lcc}", r"\toprule",
           r"rule & $\{x,x^2,x^3\}$ & $M(\{0.75\})$ \\", r"\midrule"]
    for r in CWRU_RULES:
        name = {"lin": "linear", "pooled": "pooled", "qda": "QDA", "cop_margin": "Copeland",
                "posterior": "posterior"}[r]
        cells = " & ".join(f"{c18['dictionaries'][d]['accuracy_mean'][r]:.3f}$\\,\\pm\\,$"
                           f"{c18['dictionaries'][d]['accuracy_sd'][r]:.3f}" for d in dnames)
        out.append(f"{name} & {cells} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


CHECK_ROWS = [
    ("C1", r"Th.~\ref{P-thm:t1}", "moment system vs weighted projection", r"$\max|\Delta k|<10^{-10}$", "c01"),
    ("C2", r"Th.~\ref{P-thm:t1p}", "moment reading vs LLR reading as $\\delta\\to0$", "monotone to $0$", "c02"),
    ("C3", r"Th.~\ref{P-thm:t2}", "fixed points vs direct minimisation", r"$1-\cos<10^{-8}$", "c03"),
    ("C3b", r"Th.~\ref{P-thm:t2}", "scan over $\\lambda$ vs fixed point and global search", r"rel.\ gap $<10^{-6}$", "c03b"),
    ("C4", r"Th.~\ref{P-thm:t3}", "ceilings and monotonicity of $J_\\lambda(s)$", "no violation", "c04"),
    ("C5", r"Th.~\ref{P-thm:t4}", "sign agreement with the Bayes rule", "non-increasing, halved", "c05"),
    ("C6", r"P\ref{P-prop:reduce}", "binary reduction, direction and scale", r"$1-\cos<10^{-10}$", "c06"),
    ("C7", r"P\ref{P-prop:masking}", "masking on a collinear triple", "masked at $s=1$ only", "c07"),
    ("C8", r"P\ref{P-prop:plugin}", "excess risk against the plug-in bound", "no violation", "c08"),
    ("C9", r"P\ref{P-prop:jm}", "monotonicity and ceiling of $J_M(s)$", "no violation", "c09"),
    ("C14", r"Th.~\ref{P-thm:t5}", "$P_e(N)$ against the Gaussian reading", r"$|\Delta|<0.02$, $N\ge32$", "c14"),
    ("C15", r"Th.~\ref{P-thm:t5}", "ordering of the $\\lambda$-family at fixed $N$", "$r=1$ member not worse", "c15"),
    ("C15b", r"Th.~\ref{P-thm:t5}", "LR vs equalised threshold; error-minimising thresholds", "crossover kept", "c15b"),
    ("C16", r"\S\ref{P-sec:sum-mary}", "mean dominance; additive scores vs Copeland", "reported", "c16"),
    ("C17", r"\S\ref{P-sec:numeric}", "six completions on 120 configurations", "reported", "c17"),
    ("C17b", r"P\ref{P-prop:complete}", "Copeland vs projection without a Condorcet winner", "reported", "c17b"),
    ("C18", r"\S\ref{P-sec:real}", "CWRU, four classes, held-out recordings", "reported", "c18"),
    ("C18b", r"\eqref{P-eq:dominance}", "dominance margin vs observed confusion, CWRU", r"match $\ge0.80$", "c18b"),
    ("C20", r"P\ref{P-prop:estimated}", "estimated moments: raw bound, rate $n^{-1}$ of $1-\\cos$", "rate in 12 series", "c20"),
    ("C20b", r"P\ref{P-prop:estimated}", "whitened bound, bracket of $\\hat J_\\lambda$", "no violation", "c20b"),
]
OUTCOME = {True: r"\textsc{pass}", False: r"\textsc{fail}", None: "---"}


def _outcome(res: dict, key: str):
    """PASS, or for a check registered with a reading instead of a threshold, whether it held."""
    if key == "c15b":
        return res["tp4"]["crossover_preserved"]
    if key == "c18b":
        return res["prediction_holds"]
    return res.get("PASS")


def table3() -> list[str]:
    """Supplementary table: the pre-registered checks and their outcome."""
    out = [r"\begin{tabular}{llllc}", r"\toprule",
           r"code & claim & what is computed & pre-registered threshold & outcome \\", r"\midrule"]
    for code, claim, what, thr, key in CHECK_ROWS:
        passed = _outcome(load_result(key), key)
        out.append(f"{code} & {claim} & {what} & {thr} & {OUTCOME[passed]} " + r"\\")
    out += [r"\midrule",
            r"\multicolumn{5}{l}{\footnotesize C10--C13 and C19 are registered in the same "
            r"file and are not reported in this paper.} \\",
            r"\bottomrule", r"\end{tabular}"]
    return out


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "numbers.tex").write_text("\n".join(numbers()) + "\n")
    (out_dir / "table1.tex").write_text("\n".join(table1()) + "\n")
    (out_dir / "table2.tex").write_text("\n".join(table2()) + "\n")
    (out_dir / "table3.tex").write_text("\n".join(table3()) + "\n")


if __name__ == "__main__":
    build(OUT)
    print(f"wrote {len(numbers())} macros and three tables to {OUT}")
