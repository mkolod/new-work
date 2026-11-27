"""Paper 2, V9-4 (docs/decisions.md, 2026-11-12 specification made concrete 2026-11-16): operating characteristics of
theta's estimator of record (OLS with occupation effects, CR3, t(G-1)) on the REALIZED layout: the 177 rows (59 new
tasks, 118 comparators, 33 occupations, pair ids), no flagged statements, the dry run's latent label model (p2_sim),
gamma_o drawn once (seed [20261116, 1000]), eta_o ~ N(0, 0.3^2) per replication, rater accuracy 0.45. Cells: true-label
theta in {0, +0.10, -0.10} and two boundary cells whose rated target is +-0.10. 2,000 replications per cell,
default_rng([20261116, cell]). No outcome data are used (only the layout). Writes sim_theta_realized.json.

Usage (repository root): PYTHONPATH=src taskset -c 5 python papers/p2_new_work/analysis/postfreeze/sim_theta_realized.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim

HERE = Path(__file__).resolve().parent
INT = Path("data/interim/p2")
ACC, REPS = 0.45, 2000


def layout() -> sim.H2Layout:
    key = pd.read_parquet(INT / "h2_items_key.parquet")
    occs = sorted(key.occ.unique())
    oi = {o: i for i, o in enumerate(occs)}
    new = key[key.is_new == 1].reset_index(drop=True)
    comp = key[key.is_new == 0].reset_index(drop=True)
    pos = {str(t): i for i, t in enumerate(new.task_id.astype(str))}
    occ_new = new.occ.map(oi).to_numpy()
    occ_comp = comp.occ.map(oi).to_numpy()
    pair = comp.pair_id.astype(str).map(pos).to_numpy()
    assert (occ_new[pair] == occ_comp).all()
    gamma = np.random.default_rng([20261116, 1000]).normal(0, sim.SIG_G, len(occs))
    g = gamma[occ_comp]
    p0 = stats.norm.cdf(sim.C1 - g).mean()
    p2 = (1 - stats.norm.cdf(sim.C2 - g)).mean()
    return sim.H2Layout(gamma, occ_new, np.zeros(len(occ_new), bool), occ_comp, pair,
                        np.zeros(len(occ_comp), bool), len(occ_new), np.array([p0, 1 - p0 - p2, p2]))


def main() -> None:
    lay = layout()
    cells = [{"theta_true": 0.0}, {"theta_true": 0.10}, {"theta_true": -0.10},
             {"theta_true": 0.10 / ACC, "boundary": True}, {"theta_true": -0.10 / ACC, "boundary": True}]
    res = {"label": "post-freeze V9-4 (docs/decisions.md 2026-11-16), exploratory", "accuracy": ACC, "reps": REPS,
           "N": int(len(lay.occ_new) + len(lay.occ_comp)), "G": int(len(lay.gamma)), "cells": []}
    for i, c in enumerate(cells):
        shift = sim.h2_shift_for(lay, c["theta_true"])
        target = ACC * sim.h2_truth(lay, shift, True)
        rng = np.random.default_rng([20261116, i])
        r = []
        for _ in range(REPS):
            out = sim.h2_outcome(lay, shift, ACC, rng)
            y, new, occ = sim.h2_arrays(lay, out, True)
            f = est.within_gap(y, new, occ)
            r.append((f["est"], f["se"], *f["ci90"], *f["ci95"], f["p"]))
        a = np.array(r)
        b, se, l90, h90, l95, h95, p = a.T
        eq = (l90 > -0.10) & (h90 < 0.10)
        row = {**c, "rated_target": target, "bias": float(b.mean() - target), "sd": float(b.std(ddof=1)),
               "mean_se": float(se.mean()), "se_over_sd": float(se.mean() / b.std(ddof=1)),
               "coverage90": float(((l90 <= target) & (target <= h90)).mean()),
               "coverage95": float(((l95 <= target) & (target <= h95)).mean()),
               "share_p_below_0_05": float((p < 0.05).mean()), "equiv_rate": float(eq.mean()),
               "mcse_equiv": math.sqrt(eq.mean() * (1 - eq.mean()) / REPS)}
        res["cells"].append(row)
        print(json.dumps(row), flush=True)
    (HERE / "sim_theta_realized.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
