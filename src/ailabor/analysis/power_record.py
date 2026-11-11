"""Paper 2, section 12: H1's MDE and power under the p-value of record, the studentised
permutation test (author decision 2026-11-05; p2_estimators.permutation_p). SIMULATED outcomes on
the real layout (real units, write-in counts, exposure; p2_realdry.real_h1_layout); no real
outcome is read.

Cells: totals of new titles large (about 2,000 a sample) or small (about 500) x overdispersion
phi 1 or 3, as the real-layout dry run (check 1). Per cell: beta1 = m x the MDE of record (the
CR1 MDE of the real-layout dry run, 2.80 x mean CR1 se at beta1 = 0) for m in GRID (2,000
replications each), and beta1 = +-Delta (1,000 each); beta3 = 0. Each replication draws the
outcome, then the 999 permutations, as the record does (`permutation_p`, H1's call in
p2_analysis.analyse_h1).

MDE under the record (choice logged 2026-11-06): the beta1 at which the rejection rate reaches
0.80, by linear interpolation between adjacent grid points (a probit fit of rejection on beta1
over the grid is shown beside it).

Run (tmux, taskset): python -m ailabor.analysis.p2_power_record run --cell large_phi1
--scenario large_phi1_m1.00 (one process per scenario); then summarize
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim

D1 = float(np.log(1.25))
PERMS = 999
GRID = (1.00, 1.05, 1.10, 1.15, 1.20)
REPS_GRID, REPS_DELTA = 2000, 1000
# MDE of record of the real-layout dry run (CR1, preregistration section 12)
MDE_CR1 = {("large", 1.0): 0.097, ("large", 3.0): 0.164, ("small", 1.0): 0.194,
           ("small", 3.0): 0.332}
CELLS = {f"{s}_phi{p:g}": (s, p) for (s, p) in MDE_CR1}


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def out_dir() -> Path:
    from ailabor.utils import io
    return io.paths()["interim"] / "p2" / "power_record"


def report_path() -> Path:
    return _root() / "papers" / "p2_new_work" / "analysis" / "dryrun" / "power_record.json"


def log(msg: str) -> None:
    (_root() / "logs").mkdir(exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(_root() / "logs" / "p2_power_record.log", "a") as f:
        f.write(line + "\n")


def mem_check(min_gb: float = 40.0) -> None:
    with open("/proc/meminfo") as f:
        kb = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable"))
    if kb / 2 ** 20 < min_gb:
        raise SystemExit(f"MemAvailable {kb / 2 ** 20:.1f} GB < {min_gb} GB: stopped")


def scenarios(cell: str) -> list[dict]:
    size, phi = CELLS[cell]
    out = [{"name": f"{cell}_m{m:.2f}", "beta1": m * MDE_CR1[(size, phi)], "reps": REPS_GRID,
            "seed": [20261106, int(size == "large"), int(phi), i]} for i, m in enumerate(GRID)]
    out += [{"name": f"{cell}_{lab}D", "beta1": sg * D1, "reps": REPS_DELTA,
             "seed": [20261106, int(size == "large"), int(phi), 10 + int(sg > 0)]}
            for lab, sg in (("+", 1), ("-", -1))]
    return out


def run_scenario(cell: str, name: str, reps: int | None = None) -> Path:
    from ailabor.analysis import p2_realdry as R
    size, phi = CELLS[cell]
    sc = next(x for x in scenarios(cell) if x["name"] == name)
    lay = R.real_h1_layout(size)
    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    path = od / f"pr_{name}.parquet"
    rng = np.random.default_rng(sc["seed"])
    n = reps or sc["reps"]
    for i in range(n):
        mem_check()
        o = sim.h1_outcome(lay, sc["beta1"], 0.0, phi, rng)
        w = sim.h1_wide(lay, o["k19"], lay.n[2019], o["k24"], lay.n[2024])
        r = est.permutation_p(w, "E", rng, PERMS)
        rows.append({"scenario": name, "rep": i, "beta1": sc["beta1"], "b1": r["est"],
                     "t": r["t"], "p": r["p"], "p_unstudentised": r["p_unstudentised"]})
        if (i + 1) % 250 == 0 or i + 1 == n:
            pd.DataFrame(rows).to_parquet(path)
            log(f"{name}: {i + 1}/{n} {time.time() - t0:.0f}s")
    return path


def mde_interp(beta: np.ndarray, power: np.ndarray, target: float = 0.80) -> float | None:
    """Linear interpolation of the grid's power curve to `target` (None if not bracketed)."""
    for j in range(len(beta) - 1):
        if (power[j] - target) * (power[j + 1] - target) <= 0 and power[j + 1] != power[j]:
            return float(beta[j] + (target - power[j]) * (beta[j + 1] - beta[j])
                         / (power[j + 1] - power[j]))
    return None


def mde_probit(beta: np.ndarray, reject: np.ndarray, target: float = 0.80) -> float:
    """Probit of rejection on beta1 over the grid's replications; the beta1 at `target`."""
    import statsmodels.api as sm
    f = sm.Probit(reject.astype(float), sm.add_constant(beta)).fit(disp=0)
    a, b = f.params
    return float((stats.norm.ppf(target) - a) / b)


def summarize() -> dict:
    out = {"label": "SIMULATED outcomes on the real layout; H1 p-value of record = studentised "
                    "permutation (999 draws); 5% two-sided", "delta": D1, "cells": {}}
    for cell, (size, phi) in CELLS.items():
        fs = sorted(out_dir().glob(f"pr_{cell}_*.parquet"))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d["rej"] = d.p <= 0.05
        d["rej_u"] = d.p_unstudentised <= 0.05
        g = d.groupby("scenario").agg(beta1=("beta1", "first"), n=("rej", "size"),
                                      power=("rej", "mean"), power_unstud=("rej_u", "mean"))
        grid = g[g.index.str.contains("_m")].sort_values("beta1")
        dd = d[d.scenario.isin(grid.index)]
        mi = mde_interp(grid.beta1.to_numpy(), grid.power.to_numpy())
        mp = mde_probit(dd.beta1.to_numpy(), dd.rej.to_numpy())
        out["cells"][cell] = {
            "mde_cr1_record": MDE_CR1[(size, phi)],
            "mde_studentised_perm": mi, "mde_studentised_perm_probit": mp,
            "mde_over_delta": None if mi is None else mi / D1,
            "ratio_to_cr1_mde": None if mi is None else mi / MDE_CR1[(size, phi)],
            "power_grid": {f"{r.beta1:.4f}": {"power": r.power, "n": int(r.n),
                                              "mcse": float(np.sqrt(r.power * (1 - r.power) / r.n))}
                           for r in grid.itertuples()},
            "power_plus_delta": float(g.loc[f"{cell}_+D", "power"]),
            "power_minus_delta": float(g.loc[f"{cell}_-D", "power"]),
            "n_delta": int(g.loc[f"{cell}_+D", "n"]),
            "mean_b1_bias_at_grid": float((dd.b1 - dd.beta1).mean())}
    report_path().write_text(json.dumps(out, indent=1))
    return out


def time_reps(reps: int = 5) -> dict:
    from ailabor.analysis import p2_realdry as R
    lay = R.real_h1_layout("large")
    rng = np.random.default_rng(0)
    t0 = time.time()
    for _ in range(reps):
        o = sim.h1_outcome(lay, 0.1, 0.0, 3.0, rng)
        w = sim.h1_wide(lay, o["k19"], lay.n[2019], o["k24"], lay.n[2024])
        est.permutation_p(w, "E", rng, PERMS)
    return {"s_per_rep": (time.time() - t0) / reps}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summarize", "time"])
    ap.add_argument("--cell", choices=list(CELLS))
    ap.add_argument("--scenario")
    ap.add_argument("--reps", type=int)
    a = ap.parse_args(argv)
    if a.mode == "run":
        run_scenario(a.cell, a.scenario, a.reps)
    elif a.mode == "time":
        print(json.dumps(time_reps()))
    else:
        print(json.dumps(summarize(), indent=1))


if __name__ == "__main__":
    main()
