# Pairwise-Reconciliation code supplement

[![Lean](https://github.com/SZabolotnii/Pairwise-Reconciliation-code-supplement/actions/workflows/lean.yml/badge.svg)](https://github.com/SZabolotnii/Pairwise-Reconciliation-code-supplement/actions/workflows/lean.yml)

Code, frozen simulation results and Lean 4 sources for the manuscript

**Reconciling Pairwise Polynomial Decision Rules in Multi-Alternative Signal Discrimination**
*S. Zabolotnii, A. Chepynoha, O. Zhyla* (in preparation).

The manuscript itself is not part of this repository. Some source comments are in
Ukrainian; identifiers and outputs are in English.

The supplement of the earlier letter (IEEE Signal Processing Letters, 2026,
[doi:10.1109/LSP.2026.3754945](https://doi.org/10.1109/LSP.2026.3754945)) is a separate
repository, [PMOPD-code-supplement](https://github.com/SZabolotnii/PMOPD-code-supplement).
The two papers share part of the frozen results.

## What reproduces what

| manuscript | file |
|---|---|
| all numbers in the text (macros) and Tables 1–3 | `study/make_tex_c1.py` (from the frozen JSON below) |
| Figures 1 and 2 | `paper_c1/make_figs.py --en` |
| Section 3.5, the reference-hypothesis rule against the duels (exact arithmetic) | `verification/reference_rule_example.py` |
| Section 5, the intransitive example and the pairwise normal system | `verification/p2_intransitivity.py` (shared core) |
| Section 5, covariance dispersion under a common noise law | `verification/s1_risk_common_noise.py` |
| Section 7, Theorem 4: Copeland ties and conservativeness | `verification/v1_copeland_ties.py` |
| Section 8, Theorem 5: check K1 (Table 3; `table1.tex`) | `study/checks/k01_pe_bound_M.py` → `study/results/k01.json` |
| Section 9, undecided frequency against s and M, two seeds (Figure 1) | `verification/v3_gap_vs_s_M.py`, `verification/v3_gap_vs_s_M_repro.py` |
| Section 9, N observations per decision (Figure 2) | `verification/v10_N_observations.py` |
| Section 9, rule comparison (Table 1; `table2.tex`) | `verification/v8_table1.py` |
| Section 9, training size (Table 2; `table3.tex`) | `verification/v4_baselines_trainsize.py` |
| Section 9, quadratic discrimination on x with unequal variances | `verification/v18_qda_heteroscedastic.py` |
| Section 9, the reference-hypothesis rule: check K2 | `study/checks/k02_reference_rule.py` → `study/results/k02.json` |
| Appendix A, machine-checked statements | `Lean/`, listed in `AxAudit.lean` |

The other Python modules are imported by these scripts.

## Reproduce

```sh
python3 -m pip install -r requirements.txt
python3 reproduce.py               # regenerate the tables and macros, compare byte for byte
python3 paper_c1/make_figs.py --en # redraw Figures 1 and 2 into paper_c1_en/figs/
```

`reproduce.py` reads only the frozen JSON files in this repository. Re-running a simulation
script from the repository root (for example `python3 verification/v8_table1.py`) recomputes
its JSON from fixed seeds and overwrites the frozen copy; the long sweeps take hours.

## Lean layer

```sh
lake exe cache get && lake build
lake env lean AxAudit.lean   # axioms of the fifteen statements of Appendix A
bash <(curl -sL https://raw.githubusercontent.com/SZabolotnii/lean-ci/v1/scripts/audit-axioms.sh) GSA
```

Lean 4 `v4.26.0` with Mathlib `v4.26.0` (see `lean-toolchain`, `lake-manifest.json`).
CI ([lean-ci](https://github.com/SZabolotnii/lean-ci)) runs the build and an axiom audit
on every push and pull request. The audit fails on any axiom beyond `propext`,
`Classical.choice` and `Quot.sound`, so a `sorry`, a `native_decide` or a declared
`axiom` fails it. A passing run shows the code compiles on the standard axioms; it
does not show that the Lean statements match the theorems in the paper. The projection
identity of Theorem 1 is proved in the paper only and has no machine check.

## Licence

MIT, see `LICENSE`.
