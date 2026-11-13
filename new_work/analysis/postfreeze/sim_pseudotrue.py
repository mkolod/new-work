"""Paper 2, P8-5 (docs/decisions.md, 2026-11-12): pseudo-true coefficient of the simulation cells A/B of tost_size_sim.py:
the binomial-form PPML fitted to expected counts n*p (binomial noise removed), with p capped at 0.97 as in the
simulation and, for comparison, uncapped; averaged over 500 noise draws per cell, default_rng([20261115, cell]).
Writes sim_pseudotrue.json.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/sim_pseudotrue.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent
D = math.log(1.25)
CAP = 0.97


def main() -> None:
    lay = P.h1_layout_real()
    lay = lay[lay.E.notna()].reset_index(drop=True)
    n0, n1 = lay.n2019.to_numpy(float), lay.n2024.to_numpy(float)
    E = lay.E.to_numpy(float)
    grp = lay.major.astype("category").cat.codes.to_numpy()
    G, M = len(E), grp.max() + 1
    keep = (n0 > 0) & (n1 > 0)
    sim = json.loads((HERE / "tost_size_sim.json").read_text())["cells"]
    out = {"label": "post-freeze P8-5 (docs/decisions.md 2026-11-12)", "draws": 500, "cells": []}
    for i, c in enumerate(sim):
        if c["set"] not in ("A", "B"):
            continue
        rng = np.random.default_rng([20261115, i])
        bc, bu = [], []
        for _ in range(500):
            a = rng.normal(0, 0.2, G)
            ps = []
            for h in (-0.5, 0.5):
                u = rng.normal(0, c["sigma_u"], G)
                v = rng.normal(0, c["sigma_v"], M)[grp] if c["sigma_v"] > 0 else 0.0
                ps.append(0.5 * np.exp(a + u + v + h * c["beta"] * E))
            for cap, store in ((True, bc), (False, bu)):
                p0, p1 = (np.minimum(ps[0], CAP), np.minimum(ps[1], CAP)) if cap else (ps[0], ps[1])
                k0, k1 = n0 * p0, n1 * p1
                K = (k0 + k1)[keep]
                f = est.binom_fit_batch(K, k1[keep], np.log(n1[keep] / n0[keep]), E[keep][:, None])
                store.append(float(f[0, 1]))
        out["cells"].append({"set": c["set"], "sigma_u": c["sigma_u"], "sigma_v": c["sigma_v"], "beta": c["beta"],
                             "pseudo_true_capped": float(np.mean(bc)), "pseudo_true_uncapped": float(np.mean(bu)),
                             "sd_capped": float(np.std(bc)), "equiv_rate": c["equiv_rate"],
                             "capped_target_inside_margin": bool(abs(np.mean(bc)) < D)})
        print(out["cells"][-1], flush=True)
    (HERE / "sim_pseudotrue.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
