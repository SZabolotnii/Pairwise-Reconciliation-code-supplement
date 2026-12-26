"""Shared two-seed averaging for the undecided-frequency sweep (v3/v3_repro).

Before this module existed, ``study/make_tex_c1.py`` (the manuscript's macros) and
``paper_c1/make_figs.py`` (Figure 1) each computed this same per-configuration
average independently. That duplication is what let the two disagree earlier on
this branch -- the text citing one number while the figure showed another. Both
now call ``two_seed_average`` so there is exactly one implementation to get right.
"""
from __future__ import annotations

import numpy as np

S_RANGE = range(1, 7)


def two_seed_average(v3: dict, v3r: dict, M: int | str, field: str) -> np.ndarray:
    """Average ``field`` ('gap' or 'cycle') over the two independent seeds for
    hypothesis count `M`, returning an array of shape (n_configs, 6) indexed by
    degree s = 1..6 along axis 1.

    `v3` is `results_v3_gap_vs_s_M.json` (key "random"), `v3r` is
    `results_v3_gap_vs_s_M_repro.json` (key "rerun") -- the two independently
    seeded 30-configurations-per-M panels described in the manuscript.
    """
    key = str(M)
    a, b = v3["random"][key], v3r["rerun"][key]
    return np.array([[0.5 * (a[i]["by_s"][str(s)][field] + b[i][str(s)][field])
                       for s in S_RANGE] for i in range(len(a))])
