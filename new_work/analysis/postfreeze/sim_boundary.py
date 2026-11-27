"""Paper 2, V9-3 (docs/decisions.md, 2026-11-16): the registered equivalence rule for the title gradient recalibrated
so that the marginal pseudo-true coefficient sits exactly at +-log 1.25. Cells A and B of tost_size_sim.py (same DGP,
real layout, cap 0.97, binomial-form PPML with the CR1 se of record).

Target T(beta): mean over 500 shock draws (default_rng([20261117, cell]), common random numbers) of the PPML fitted
to the capped expected counts. beta* solves T(beta*) = +-log 1.25 (brentq). Then 2,000 replications at beta*
(default_rng([20261118, cell])), each with its own conditional target (the fit to its capped expected counts).
Writes sim_boundary.json. Usage (repository root): PYTHONPATH=src taskset -c 5-7 python .../sim_boundary.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import optimize

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent
D = math.log(1.25)
Z90 = 1.6448536269514722
CAP, REPS, BATCH, NT = 0.97, 2000, 250, 500


def mem_ok(min_gb: float = 40.0) -> None:
    with open("/proc/meminfo") as f:
        kb = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable"))
    if kb / 1e6 < min_gb:
        raise SystemExit(f"MemAvailable {kb / 1e6:.1f} GB < {min_gb} GB: stopped")


def cells() -> list[dict]:
    out = []
    for su in (0.10, 0.25):
        for s in (1, -1):
            out.append({"set": "A", "sigma_u": su, "sigma_v": 0.0, "sign": s})
    for sv in (0.05, 0.10):
        for s in (1, -1):
            out.append({"set": "B", "sigma_u": 0.10, "sigma_v": sv, "sign": s})
    return out


class Layout:
    def __init__(self) -> None:
        lay = P.h1_layout_real()
        lay = lay[lay.E.notna()].reset_index(drop=True)
        self.n0, self.n1 = lay.n2019.to_numpy(float), lay.n2024.to_numpy(float)
        self.E = lay.E.to_numpy(float)
        self.grp = lay.major.astype("category").cat.codes.to_numpy()
        self.G, self.M = len(self.E), self.grp.max() + 1
        self.keep = (self.n0 > 0) & (self.n1 > 0)


def shocks(L: Layout, c: dict, rng: np.random.Generator, B: int):
    a = rng.normal(0, 0.2, (B, L.G))
    z = []
    for _ in range(2):
        u = rng.normal(0, c["sigma_u"], (B, L.G))
        v = rng.normal(0, c["sigma_v"], (B, L.M))[:, L.grp] if c["sigma_v"] > 0 else 0.0
        z.append(a + u + v)
    return z


def probs(L: Layout, z, beta: float):
    return [np.minimum(0.5 * np.exp(z[t] + h * beta * L.E), CAP) for t, h in enumerate((-0.5, 0.5))]


def fit_expected(L: Layout, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """PPML (binomial form) on expected counts, one fit per row of p0/p1."""
    k = L.keep
    off = np.log(L.n1[k] / L.n0[k])
    out = np.empty(p0.shape[0])
    for b in range(p0.shape[0]):
        k0, k1 = L.n0 * p0[b], L.n1 * p1[b]
        out[b] = est.binom_fit_batch((k0 + k1)[k], k1[k], off, L.E[k][:, None])[0, 1]
    return out


def main() -> None:
    L = Layout()
    res = {"label": "post-freeze V9-3 (docs/decisions.md 2026-11-16), exploratory", "delta": D, "reps": REPS,
           "target_draws": NT, "units": int(L.G), "cells": []}
    t0 = time.time()
    for i, c in enumerate(cells()):
        mem_ok()
        zt = shocks(L, c, np.random.default_rng([20261117, i]), NT)
        T = lambda b: float(fit_expected(L, *probs(L, zt, b)).mean())
        tgt = c["sign"] * D
        lo, hi = sorted((0.9 * tgt, 1.3 * tgt))
        bstar = optimize.brentq(lambda b: T(b) - tgt, lo, hi, xtol=1e-7)
        T_at = T(bstar)
        # second definition: one fit to the shock-averaged capped expected counts
        p0, p1 = probs(L, zt, bstar)
        alt = float(fit_expected(L, p0.mean(0, keepdims=True), p1.mean(0, keepdims=True))[0])
        rng = np.random.default_rng([20261118, i])
        bs, ss, cond = [], [], []
        for _ in range(REPS // BATCH):
            z = shocks(L, c, rng, BATCH)
            q0, q1 = probs(L, z, bstar)
            k0 = rng.binomial(L.n0.astype(np.int64), q0)
            k1 = rng.binomial(L.n1.astype(np.int64), q1)
            for b in range(BATCH):
                K = k0[b] + k1[b]
                kp = (K > 0) & L.keep
                off = np.log(L.n1[kp] / L.n0[kp])
                X = L.E[kp][:, None]
                coef = est.binom_fit_batch(K[kp], k1[b][kp], off, X)
                se = est.binom_cr1_se_batch(K[kp].astype(float), k1[b][kp].astype(float), off, X, coef, col=0)
                bs.append(coef[0, 1]); ss.append(se[0])
            cond.append(fit_expected(L, q0, q1))
        b, s, ct = np.array(bs), np.array(ss), np.concatenate(cond)
        lo90, hi90 = b - Z90 * s, b + Z90 * s
        eq = (lo90 > -D) & (hi90 < D)
        inside = np.abs(ct) < D
        r = float(eq.mean())
        row = {**c, "beta_input": bstar, "marginal_target": T_at, "marginal_target_alt_def": alt,
               "equiv_rate": r, "mcse": math.sqrt(r * (1 - r) / len(b)),
               "coverage90_marginal": float(((lo90 <= T_at) & (T_at <= hi90)).mean()),
               "coverage90_conditional": float(((lo90 <= ct) & (ct <= hi90)).mean()),
               "mean_est": float(b.mean()), "sd_est": float(b.std(ddof=1)), "mean_se": float(s.mean()),
               "se_over_sd": float(s.mean() / b.std(ddof=1)),
               "sd_conditional_target": float(ct.std(ddof=1)),
               "share_conditional_target_inside": float(inside.mean()),
               "equiv_rate_given_conditional_outside": float(eq[~inside].mean()) if (~inside).any() else None,
               "n_conditional_outside": int((~inside).sum())}
        res["cells"].append(row)
        print(f"cell {i} {c} b*={bstar:.5f} T={T_at:.5f} alt={alt:.5f} eq={r:.4f} cov_m={row['coverage90_marginal']:.3f}"
              f" cov_c={row['coverage90_conditional']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        (HERE / "sim_boundary.json").write_text(json.dumps(res, indent=1))
    print("done")


if __name__ == "__main__":
    main()
