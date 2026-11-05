"""Paper 2, section 13 on the REAL layout (simulated outcomes only): the H1/H3 precision pass and
the timing that projects the full real-layout dry run (13.1: 2,000 replications per scenario).

`precision` fits H1's binomial-form PPML (equal to fepois, DESIGN.md 5.1) on the real units,
write-in counts and exposure with simulated new-title counts (no planted effect; the stand-in
totals of section 12, about 2,000 or 500 new titles per sample; phi 1 and 3) and reports the
median standard error and the MDE at 80% power. It is a provisional precision number for
section 12, labelled so; the preregistered numbers come from the full real-layout dry run,
which the author schedules (`time_full` gives its cost). No real outcome is read.

Run: taskset -c 0 python -m ailabor.analysis.p2_realdry precision|time [--reps N]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_sim as sim

OUT = A.OUT / "dryrun"


def _mem_ok(min_gb: float = 40.0) -> None:
    with open("/proc/meminfo") as f:
        kb = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable"))
    if kb / 1e6 < min_gb:
        raise SystemExit(f"MemAvailable {kb / 1e6:.1f} GB < {min_gb} GB: stopped")


def _layout():
    lay = P.h1_layout_real()
    return lay[lay.E.notna()].reset_index(drop=True)


def _draw(lay, size: str, phi: float, rng):
    n19, n24 = lay.n2019.to_numpy(), lay.n2024.to_numpy()
    a = rng.normal(0, 0.8, len(lay))
    base = (2000 if size == "large" else 500) / np.sum(n19 * np.exp(a))
    k19 = np.minimum(sim.nb_counts(n19 * base * np.exp(a), phi, rng), n19)
    k24 = np.minimum(sim.nb_counts(n24 * base * np.exp(a), phi, rng), n24)
    return A.wide(pd.DataFrame({"code": lay.occ, "k": k19, "n": n19}),
                  pd.DataFrame({"code": lay.occ, "k": k24, "n": n24}), lay)


def precision(reps: int = 200, seed: int = 20261105) -> dict:
    _mem_ok()
    lay = _layout()
    out = {"label": "PROVISIONAL precision on the real layout with simulated counts; replaced by "
                    "the full real-layout dry run", "reps": reps, "units": len(lay),
           "writeins": {"2019": int(lay.n2019.sum()), "2024": int(lay.n2024.sum())},
           "software_writeins": {"2019": int(lay.loc[lay.S == 1, "n2019"].sum()),
                                 "2024": int(lay.loc[lay.S == 1, "n2024"].sum())},
           "cells": {}}
    for size in ("large", "small"):
        for phi in (1.0, 3.0):
            rng = np.random.default_rng([seed, size == "large", int(phi)])
            se, se3 = [], []
            for _ in range(reps):
                w = _draw(lay, size, phi, rng)
                se.append(est.ppml_twosample(w, ["E"])["E"]["se"])
                se3.append(est.ppml_twosample(w, ["E", "S", "DS", "RS"])["S"]["se"])
            m, m3 = float(np.median(se)), float(np.nanmedian(se3))
            out["cells"][f"{size}_phi{phi:g}"] = {
                "h1_se_median": m, "h1_mde": est.mde(m), "h1_mde_over_delta": est.mde(m) / 0.2231,
                "h3_cr1_se_median": m3, "h3_cr1_mde": est.mde(m3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precision_real_layout.json").write_text(json.dumps(out, indent=1))
    return out


def time_full(reps: int = 3, seed: int = 20261105) -> dict:
    """Seconds per H1/H3 replication on the real layout with the preregistered settings (999
    permutations, 2,000 count-matched placebo sets, 50 allocation draws), and the projection for
    the full real-layout dry run (36 H1/H3 scenarios x 2,000 replications, section 13.1)."""
    _mem_ok()
    c = A.cfg()
    lay = _layout()
    rng = np.random.default_rng(seed)
    n09 = P.writein_counts(2009)
    xw = P.xwalk_2009(lay.set_index("occ").emp21)
    t0 = time.perf_counter()
    for _ in range(reps):
        w = _draw(lay, "large", 3.0, rng)
        c09 = pd.DataFrame({"code02": n09.index, "n": n09.values})
        c09["k"] = np.minimum(sim.nb_counts(c09.n.to_numpy() * 0.19, 3.0, rng), c09.n)
        A.analyse_h1(w, rng, c, A.pre_draws(c09, xw, w, rng, c["inference"]["allocation_draws"]))
        A.analyse_h3(w, rng, c)
    s = (time.perf_counter() - t0) / reps
    proj = 36 * 2000 * s / 3600
    out = {"seconds_per_replication": s, "core_hours_h1h3": proj,
           "wall_hours_on_2_cores": proj / 2, "wall_hours_on_6_cores": proj / 6,
           "note": "H2, H4 and S5 parts of the dry run took 0.14 core-hours on the stand-in "
                   "layout (DESIGN.md 7); H2 and H4 need no real layout change beyond G and "
                   "the OEWS units"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing_real_layout.json").write_text(json.dumps(out, indent=1))
    return out


def real_h1_layout(size: str = "large", seed: int = 2) -> sim.H1Layout:
    """The real layout as a p2_sim.H1Layout, so the dry-run code (p2_dryrun.h1_rep and the
    count-matched H3 of p2_recheck.h3_replay) runs on it unchanged: real units, majors, OEWS May
    2021 employment, exposure, group dummies, 2019 and 2024 write-in counts; the 2009 write-ins
    allocated to units by expected shares; the 2002 -> unit crosswalk with OEWS May 2021 shares
    (stand-in for the 2019 ACS shares of the run). Occupation effects and base rate are simulated
    as in p2_sim.h1_layout (assumptions of section 12: about 2,000 or 500 new titles per sample,
    about 40 or 10 in the software group)."""
    rng = np.random.default_rng([seed, 0 if size == "large" else 1])
    lay = _layout()
    occ = lay[["occ", "major", "emp21", "E", "S", "DS", "RS"]].copy()
    xw = P.xwalk_2009(lay.set_index("occ").emp21)
    xw = xw[xw.occ.isin(occ.occ)]
    xw = xw.assign(share=xw.share / xw.groupby("code02").share.transform("sum"))
    n09 = P.writein_counts(2009)
    c09 = pd.DataFrame({"code02": n09.index, "k": 0, "n": n09.values})
    e09 = est.Allocator(xw, occ.occ).expected(c09)
    n = {2009: np.round(e09.n.to_numpy()).astype(int), 2019: lay.n2019.to_numpy(),
         2024: lay.n2024.to_numpy()}
    a = rng.normal(0, 0.8, len(occ))
    target = 2000 if size == "large" else 500
    base = target / np.sum(n[2019] * np.exp(a))
    sw = occ.S.to_numpy() == 1
    want = 40 if size == "large" else 10
    a[sw] = np.log(want / (base * n[2019][sw].sum()))
    occ["a"] = a
    code02 = xw.sort_values("share", ascending=False).drop_duplicates("occ").set_index(
        "occ").code02
    occ["code02"] = occ.occ.map(code02).fillna("none")
    return sim.H1Layout(occ=occ, n=n, xwalk=xw, base_rate=float(base), size=size,
                        meta={"seed": seed, "n_occ": len(occ), "new_titles_target": target,
                              "software_new_target": want, "real_layout": True})


def time_dryrun(reps: int = 3, seed: int = 20261105) -> dict:
    """Seconds per replication of the dry-run code on the real layout (h1_rep with 999
    permutations, 2,000 placebo sets, 50 allocation draws; plus the count-matched H3), and the
    projection for 36 H1/H3 scenarios x 2,000 replications (section 13.1)."""
    from ailabor.analysis import p2_dryrun as D
    from ailabor.analysis import p2_recheck as RC
    _mem_ok()
    lay = real_h1_layout("large")
    sc = {"beta1": 0.0, "beta3": 0.0, "phi": 3.0, "size": "large"}
    rng, aux = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    t0 = time.perf_counter()
    for _ in range(reps):
        D.h1_rep(lay, sc, rng)
    t1 = time.perf_counter()
    for _ in range(reps):
        RC.h3_replay(lay, sc, rng, aux, verify_full=False)
    t2 = time.perf_counter()
    s1, s3 = (t1 - t0) / reps, (t2 - t1) / reps
    out = {"seconds_h1_rep": s1, "seconds_h3_matched": s3,
           "core_hours_36x2000": 36 * 2000 * (s1 + s3) / 3600}
    out["wall_hours_on_2_cores"] = out["core_hours_36x2000"] / 2
    (OUT / "timing_real_layout_dryrun.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["precision", "time", "time-dryrun"])
    ap.add_argument("--reps", type=int)
    a = ap.parse_args(argv)
    r = (precision(a.reps or 200) if a.what == "precision" else
         time_full(a.reps or 3) if a.what == "time" else time_dryrun(a.reps or 3))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
