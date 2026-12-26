#!/usr/bin/env python3
"""Generate paper_c1/generated/{numbers,table1,table2,table3}.tex.

Sources: frozen verification/results_*.json shared with the SPL letter (never re-run) and
study/results/{k01,k02}.json (checks K1 and K2). Same contract as make_tex_tsp.py: re-running build() must
reproduce the committed files byte for byte (verify_reported_values.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY / "checks"))
sys.path.insert(0, str(STUDY))
from _common import load_result  # noqa: E402
from gap_avg import two_seed_average  # noqa: E402
from make_tex_tsp import cmd, sci_literal  # noqa: E402

VERIF = STUDY.parent / "verification"
OUT = STUDY.parent / "paper_c1" / "generated"
#: English edition of C1 (D40, Journal of Classification): same numbers, English table
#: labels, plus the v18 heteroscedastic-QDA macros carried over from the SPL revision.
OUT_EN = STUDY.parent / "paper_c1_en" / "generated"
GENERATED_FILES = ("numbers.tex", "table1.tex", "table2.tex", "table3.tex")
RULES = ["lin", "pooled", "qda", "coupling", "cop_margin", "bayes"]
RULE_LABEL = {"lin": r"лінійне, $s=1$", "pooled": "спільна метрика (пулінг)",
              "qda": "QDA у просторі базису", "coupling": "попарні + зчеплення",
              "cop_margin": "попарні + Копеланд", "bayes": "оракул Байєса"}
RULE_LABEL_EN = {"lin": r"linear, $s=1$", "pooled": "common metric (pooling)",
                 "qda": "QDA in the feature space", "coupling": "pairwise + coupling",
                 "cop_margin": "pairwise + Copeland", "bayes": "Bayes oracle"}
HEAD = {"uk": {"t1": r"$\varepsilon$ & $M$ & $n$ & мед. $P_{\mathrm{emp}}/\varepsilon$ & макс. $P_{\mathrm{emp}}/\varepsilon$ & мед. $P_{\mathrm{emp}}$ без поділу (наук. форма) \\",
               "t2": r"правило & мед. похибка & парний виграш проти лінійного, п.п. \\",
               "t3": r"$n_{\mathrm{train}}$ на клас & сер. частота відмов & Копеланд $-$ пулінг, п.п. & конфігурацій з виграшем \\"},
        "en": {"t1": r"$\varepsilon$ & $M$ & $n$ & med. $P_{\mathrm{emp}}/\varepsilon$ & max. $P_{\mathrm{emp}}/\varepsilon$ & med. $P_{\mathrm{emp}}$, no split \\",
               "t2": r"rule & median error & paired gain over linear, pp \\",
               "t3": r"$n_{\mathrm{train}}$ per class & mean undecided rate, \% & Copeland $-$ pooling, pp & configurations won \\"}}
M_WORD = {3: "three", 4: "four", 5: "five", 6: "six"}
N_WORD = {"1": "one", "2": "two", "4": "four", "8": "eight", "16": "sixteen", "32": "thirtytwo"}


def frozen(name: str):
    return json.loads((VERIF / f"results_{name}.json").read_text())


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


def numbers() -> list[str]:
    v1, v3, v3r, v4 = (frozen("v1_copeland_ties"), frozen("v3_gap_vs_s_M"),
                       frozen("v3_gap_vs_s_M_repro"), frozen("v4_baselines_trainsize"))
    v10, s1, k01 = frozen("v10_N"), frozen("s1_risk"), load_result("k01")
    L = []
    # section 4 -- heteroscedasticity under one and the same noise (s1_risk)
    for s, name in [(1, "Lin"), (2, "Quad"), (3, "Cubic")]:
        het = [r["het"] for r in s1["common_noise"] if r["s"] == s]
        L.append(cmd(f"KoneHet{name}", f"{np.median(het):.3f}"))
    # section 8 -- undecided frequency vs s and M (v3 random sweep, 30 configs per M),
    # averaged over the two independent seeds v3/v3_repro via gap_avg.two_seed_average
    # -- the same function paper_c1/make_figs.py calls for Figure 1 and the SPL letter
    # uses for its own numbers, so the manuscript text, its own figure and the letter
    # agree by construction rather than by two formulas happening to match.
    gap = {M: two_seed_average(v3, v3r, M, "gap") for M in (3, 4, 5, 6)}
    all_max = max(gap[M].max() for M in (3, 4, 5, 6))
    for M in (3, 4, 5, 6):
        # a configuration counts once if it exceeds 1% at any s: report the per-s
        # maximum count instead (documented in the manuscript)
        counts = [int((gap[M][:, s - 1] > 0.01).sum()) for s in range(2, 7)]
        L.append(cmd(f"FailFracM{M_WORD[M]}", f"{max(counts)}"))
    L.append(cmd("FailMaxOverall", pct(all_max)))
    for s in range(2, 7):
        n = sum(int((gap[M][:, s - 1] > 0.01).sum()) for M in (3, 4, 5, 6))
        L.append(cmd(f"FailNgtOnePctS{['', '', 'two', 'three', 'four', 'five', 'six'][s]}", f"{n}"))
    # section 8 -- dependence on N (worst configuration)
    for key, word in N_WORD.items():
        L.append(cmd(f"WorstFailN{word}", pct(v10["worst"][key], 2)))
    # section 8 -- Copeland ties (v1)
    fu = v1["fail_unique_max_by_M"]
    L += [cmd("TiesFracUniqueMfive", pct(fu["5"]["weighted_frac_unique_max_given_fail"])),
          cmd("TiesMismatchCop", v1["part3_conservativeness"]["mismatch_counts_vs_condorcet_winner"]["cop_margin"]),
          cmd("TiesDecisiveEvents", thousands(v1["part3_conservativeness"]["n_decisive_events_total"])),
          cmd("TiesGainDecisive", pct(v1["summary_all"]["cop_margin"]["median_gain_decisive_component"], 2)),
          cmd("TiesGainFail", pct(v1["summary_all"]["cop_margin"]["median_gain_fail_component"], 2)),
          cmd("TiesWinsVsPooled", v1["summary_all"]["cop_margin"]["wins_vs_pooled"]),
          cmd("TiesNconfigs", v1["summary_all"]["n_configs"])]
    # section 7 -- K1
    L += [cmd("KoneViolations", len(k01["violations"])),
          cmd("KoneMaxRatio", f"{max(r['ratio'] for r in k01['rows']):.3f}"),
          cmd("KoneNconfigs", k01["n_configs"]),
          cmd("KoneNev", thousands(k01["n_ev"])),
          cmd("KoneNmom", thousands(k01["n_mom"]))]
    # section 8 -- K2, the predecessor's reference-hypothesis rule
    k02 = load_result("k02")["summary"]
    ref, by_m = k02["all"], k02["by_M"]
    vs = ref["reference_1_vs"]
    L += [cmd("RefErr", f"{ref['median_error']['reference_1']:.3f}"),
          cmd("RefCopWins", vs["cop_margin"]["reference_worse"]),
          cmd("RefWinsCop", vs["cop_margin"]["reference_better"]),
          cmd("RefCopDiff", f"{vs['cop_margin']['median_diff_pp']:.2f}"),
          cmd("RefCplWins", vs["coupling"]["reference_worse"]),
          cmd("RefWinsPooled", vs["pooled"]["reference_better"]),
          cmd("RefWinsLin", vs["lin"]["reference_better"]),
          *(cmd(f"RefCopDiffM{M_WORD[M]}",
                f"{by_m[str(M)]['reference_1_vs']['cop_margin']['median_diff_pp']:.2f}") for M in (3, 4, 5)),
          cmd("RefOverrule", pct(ref["overrule_1"]["median"])),
          cmd("RefOverruleMax", pct(ref["overrule_1"]["max"], 0)),
          cmd("RefSpread", f"{ref['error_spread_pp']['median']:.1f}"),
          cmd("RefSpreadMax", f"{ref['error_spread_pp']['max']:.0f}")]
    return L


def numbers_v18() -> list[str]:
    """English edition only: the heteroscedastic-QDA comparison of the SPL revision
    (verification/v18_qda_heteroscedastic.py), panel of table2, s = 3, L = 2.5,
    standard deviations in [2/3, 3/2] ('het'); 'unit' is the equal-variance control."""
    v18 = frozen("v18_qda_heteroscedastic")
    c, rows = v18["cells"], v18["rows"]
    g, gm = c["gauss/het/L2.5"], c["gamma/het/L2.5"]

    def cop_over_coupling(key: str) -> int:
        return sum(r["coupling/s3"] < r["copeland/s3"] for r in rows[key])

    return [cmd("QdaGaussCopBehind", f"{-g['copeland/s3']['vs_qda_pp']:.2f}"),
            cmd("QdaGammaClosed", f"{gm['qda']['closed']:.2f}"),
            cmd("QdaGammaCopClosed", f"{gm['copeland/s3']['closed']:.2f}"),
            cmd("QdaGammaCplClosed", f"{gm['coupling/s3']['closed']:.2f}"),
            cmd("QdaGammaCopWins", gm["copeland/s3"]["beats_qda"]),
            cmd("QdaGammaCplWins", gm["coupling/s3"]["beats_qda"]),
            cmd("QdaCplOverCopHet", cop_over_coupling("gamma/het/L2.5")),
            cmd("QdaCplOverCopUnit", cop_over_coupling("gamma/unit/L2.5")),
            cmd("QdaNconfigs", gm["n"])]


def table1(lang: str = "uk") -> list[str]:
    k01 = load_result("k01")
    out = [r"\begin{tabular}{llrrrr}", r"\toprule", HEAD[lang]["t1"], r"\midrule"]
    for eps, byM in k01["summary"].items():
        for M, r in byM.items():
            out.append(f"{eps} & {M} & {r['n']} & {r['median_ratio']:.4f} & {r['max_ratio']:.4f} & ${sci_literal(r['median_p_unsplit'])}$ " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table2(lang: str = "uk") -> list[str]:
    rows = frozen("v8_table1")
    label = RULE_LABEL if lang == "uk" else RULE_LABEL_EN
    out = [r"\begin{tabular}{lrr}", r"\toprule", HEAD[lang]["t2"], r"\midrule"]
    lin = np.array([r["lin"] for r in rows])
    for k in RULES:
        err = np.array([r[k] for r in rows])
        gain = 100 * np.median(lin - err)
        out.append(f"{label[k]} & {np.median(err):.3f} & {gain:+.2f} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table3(lang: str = "uk") -> list[str]:
    top6 = frozen("v4_baselines_trainsize")["part2_summary"]["top6"]
    out = [r"\begin{tabular}{rrrr}", r"\toprule", HEAD[lang]["t3"], r"\midrule"]
    for n in ("500", "2000", "10000"):
        r = top6[n]
        out.append(f"{thousands(int(n))} & {pct(r['mean_pfail'])} & {100 * r['mean_cop_minus_pool']:+.2f} & {r['n_cfg_cop_beats_pool']}/6 " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def build(out_dir: Path, lang: str = "uk") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    macros = numbers() + (numbers_v18() if lang == "en" else [])
    (out_dir / "numbers.tex").write_text("\n".join(macros) + "\n")
    (out_dir / "table1.tex").write_text("\n".join(table1(lang)) + "\n")
    (out_dir / "table2.tex").write_text("\n".join(table2(lang)) + "\n")
    (out_dir / "table3.tex").write_text("\n".join(table3(lang)) + "\n")


def build_en(out_dir: Path) -> None:
    build(out_dir, "en")


if __name__ == "__main__":
    build(OUT)
    build_en(OUT_EN)
    print(f"wrote {len(numbers())} macros and three tables to {OUT} and {OUT_EN}")
