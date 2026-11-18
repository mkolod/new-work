"""Paper 2, post-freeze item P2 (docs/decisions.md, 2026-11-11): size of the registered equivalence rule
for the new-title gradient (the 90% CR1 interval of the two-sample PPML inside +-log 1.25) at the
margin, on FRESH simulation seeds, on the real layout (units, exposure, SOC major groups and the
write-in totals n seen at layout; no outcome count is used), with the corrected non-match prevalence
(0.5, a post-freeze input), shared major-group x year shocks and differential measurement error.
Writes tost_size_sim.json beside this file.

Usage (from the repository root, in tmux): python papers/p2_new_work/analysis/postfreeze/tost_size_sim.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent
DELTA = math.log(1.25)
Z90 = 1.6448536269514722
REPS, BATCH, CAP = 2000, 250, 0.97


def mem_ok(min_gb: float = 40.0) -> None:
    with open("/proc/meminfo") as f:
        kb = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable"))
    if kb / 1e6 < min_gb:
        raise SystemExit(f"MemAvailable {kb / 1e6:.1f} GB < {min_gb} GB: stopped")


def cells() -> list[dict]:
    out = []
    for su in (0.10, 0.25):
        for b in (DELTA, -DELTA):
            out.append({"set": "A", "sigma_u": su, "sigma_v": 0.0, "beta": b})
    for sv in (0.05, 0.10):
        for b in (DELTA, -DELTA):
            out.append({"set": "B", "sigma_u": 0.10, "sigma_v": sv, "beta": b})
    for s in (0.25, 0.5):
        for g in (-0.05, 0.0, 0.05):
            for b in (DELTA, -DELTA):
                out.append({"set": "C", "sigma_u": 0.10, "sigma_v": 0.0, "beta": b, "share": s,
                            "gamma": g})
    return out


def simulate(cell: dict, lay, rng: np.random.Generator, B: int):
    n0, n1 = lay.n2019.to_numpy(), lay.n2024.to_numpy()
    E = lay.E.to_numpy(float)
    grp = lay.major.astype("category").cat.codes.to_numpy()
    G, M = len(E), grp.max() + 1
    half = np.array([-0.5, 0.5])

    def comp(scale, beta, su, sv):
        a = rng.normal(0, 0.2, (B, G))
        out = []
        for t in range(2):
            u = rng.normal(0, su, (B, G))
            v = rng.normal(0, sv, (B, M))[:, grp] if sv > 0 else 0.0
            out.append(scale * np.exp(a + u + v + half[t] * beta * E))
        return out

    if cell["set"] in ("A", "B"):
        p0, p1 = comp(0.5, cell["beta"], cell["sigma_u"], cell["sigma_v"])
    else:
        s = cell["share"]
        g0, g1 = comp(s * 0.5, cell["beta"], cell["sigma_u"], 0.0)
        f0, f1 = comp((1 - s) * 0.5, cell["gamma"], 0.10, 0.0)
        p0, p1 = g0 + f0, g1 + f1
    capped = float(((p0 > CAP).mean() + (p1 > CAP).mean()) / 2)
    p0, p1 = np.minimum(p0, CAP), np.minimum(p1, CAP)
    k0 = rng.binomial(n0, p0)
    k1 = rng.binomial(n1, p1)
    return k0, k1, n0, n1, E, capped


def fit(k0, k1, n0, n1, E):
    """Two-sample PPML in its binomial form with the CR1 se of record, per replication. Units with
    no write-in in a sample or no non-match in both are dropped, as in the registered code."""
    ests, ses = [], []
    for b in range(k0.shape[0]):
        K = k0[b] + k1[b]
        keep = (K > 0) & (n0 > 0) & (n1 > 0)
        off = np.log(n1[keep] / n0[keep])
        X = E[keep][:, None]
        coef = est.binom_fit_batch(K[keep], k1[b][keep], off, X)
        se = est.binom_cr1_se_batch(K[keep].astype(float), k1[b][keep].astype(float), off, X,
                                    coef, col=0)
        ests.append(coef[0, 1])
        ses.append(se[0])
    return np.array(ests), np.array(ses)


def main() -> None:
    lay = P.h1_layout_real()
    lay = lay[lay.E.notna()].reset_index(drop=True)
    res = {"label": "post-freeze P2 (docs/decisions.md 2026-11-11); fresh seeds default_rng([20261111, cell])",
           "delta": DELTA, "reps": REPS, "units": int(len(lay)), "cells": []}
    t0 = time.time()
    for i, c in enumerate(cells()):
        mem_ok()
        rng = np.random.default_rng([20261111, i])
        b_all, s_all, cap = [], [], []
        for _ in range(REPS // BATCH):
            k0, k1, n0, n1, E, capped = simulate(c, lay, rng, BATCH)
            b, s = fit(k0, k1, n0, n1, E)
            b_all.append(b); s_all.append(s); cap.append(capped)
        b, s = np.concatenate(b_all), np.concatenate(s_all)
        equiv = (b - Z90 * s > -DELTA) & (b + Z90 * s < DELTA)
        r = float(equiv.mean())
        res["cells"].append({**c, "equiv_rate": r, "mcse": math.sqrt(r * (1 - r) / len(b)),
                             "mean_est": float(b.mean()), "sd_est": float(b.std()),
                             "mean_se": float(s.mean()), "capped_share": float(np.mean(cap))})
        print(f"cell {i} {c} equiv {r:.4f} mean_est {b.mean():+.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        (HERE / "tost_size_sim.json").write_text(json.dumps(res, indent=1))
    print("done")


if __name__ == "__main__":
    main()
