"""Paper 2 dry-run re-checks after the author's decisions of 2026-11-01 (PR #121), SIMULATED data
only. Rules, criteria and fallbacks were fixed before running: papers/p2_new_work/analysis/dryrun/
DESIGN.md section 10.

- H3 (decision 1a, DESIGN 10.3): placebo sets restricted to sets whose summed 2019 new-title count is
  within a factor 2 of the software group's.
- H4 (decision 2c then 2b, DESIGN 10.4-10.5): truth = the estimand beta4 + J_g (aggregation term);
  donor triples restricted to summed May 2019 employment within a factor 2 of the group's.
- Power rule (DESIGN 10.1, proposed, for the author's confirmation): power >= 0.80 for both signs at
  section 12's provisional MDE in each listed cell; otherwise "unusable" and the fallback applies.

Every replication REPLAYS the first run's stream (default_rng(seed), consumed exactly as h1_rep and
h4_rep did) and is checked against the stored first-run numbers; new random sets come from a
separate stream default_rng([*seed, 1101]).

Commands (each process pinned to P2_CORE; compute guard of p2_dryrun):
  run --part h3|h4 --scenario NAME   one scenario, 2,000 replications
  sched --cores 15,16,17,18,19       every scenario, one process per core, longest first
  summarize                          recheck.json beside summary.json
  probe --part h3|h4 --reps R        time R replications (no output files)
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ailabor.analysis import p2_dryrun as DR

OUT = Path(os.environ.get("P2_RECHECK_OUT", DR.OUT.parent / "recheck"))
AUX = 1101                   # entropy suffix of the separate stream for the new random sets
RATIO = 2.0                  # DESIGN 10.3 and 10.5: within a factor 2 (for the author to confirm)
VERIFY_FULL = 10             # first replications per H1 scenario with the costly replay checks
LOGNAME = "p2_recheck.log"
# DESIGN 10.1: section 12's provisional MDEs, the cells of the power rule
MDE_PROV = {"H3": {"large_phi1": 1.1, "large_phi3": 1.1},
            "H4a": {"emp_sd0.1": 0.3, "emp_sd0.2": 0.6},
            "H4b": {"wage_sd0.05": 0.15, "wage_sd0.1": 0.30}}
POWER_MIN = 0.80


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    d = Path(os.environ.get("AILABOR_LOGS", DR.LOGS))
    d.mkdir(parents=True, exist_ok=True)
    with open(d / LOGNAME, "a") as f:
        f.write(line + "\n")


# =========================================================================== replays

def h3_replay(lay, sc: dict, rng: np.random.Generator, aux: np.random.Generator,
              verify_full: bool, perms: int = 999, n_random: int = 2000,
              draws: int = 50) -> dict:
    """One H1/H3 replication: replays h1_rep's use of `rng` exactly (outcome, 999 permutations,
    2,000 random placebo sets, 50 allocation draws), skipping only the fits that do not touch the
    stream, then runs H3 with count-matched placebo sets drawn from `aux`."""
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_sim as sim
    out = sim.h1_outcome(lay, sc["beta1"], sc["beta3"], sc["phi"], rng)
    o = lay.occ
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    r1 = est.ppml_twosample(w, ["E"])
    e_all = w["E"].to_numpy(float)
    for _ in range(perms):                     # permutation_p's draws
        rng.permutation(e_all)
    r3 = est.ppml_twosample(w, ["E", "S", "DS", "RS"])
    donors = o[(o.S == 0) & (o.DS == 0) & (o.RS == 0)][["occ", "major"]]
    sets0 = est.placebo_sets(donors, "major", "15", 3, n_random, rng)
    alloc = lay.meta.setdefault("allocator", est.Allocator(lay.xwalk, o.occ))
    pres = []
    for _ in range(draws):
        al = alloc.draw(out["c09"], rng)
        if verify_full:
            pres.append(sim.h1_wide(lay, al.k.to_numpy(), al.n.to_numpy(), out["k19"],
                                    lay.n[2019]))
    S = o.S.to_numpy() == 1
    rec = {"b1": r1["E"]["est"], "b3": r3["S"]["est"], "K19": int(out["k19"].sum()),
           "K24": int(out["k24"].sum()), "K_soft": int(out["k19"][S].sum())}
    if verify_full:
        ri0 = est.group_ri(w, "S", sets0, ["E"], ["DS", "RS"])
        c0 = est.ri_interval_exact(ri0["est"], ri0["placebo"], 0.05)
        pre = est.pretrend(pres, "E")
        rec.update({"v_p3_ri": ri0["p"], "v_lo95_3": c0[0], "v_hi95_3": c0[1],
                    "v_b_pre": pre["est"]})
    # count-matched placebo sets (DESIGN 10.3)
    k19 = pd.Series(out["k19"], index=o.occ.to_numpy())
    don = donors.assign(k19=k19.loc[donors.occ].to_numpy())
    target = float(out["k19"][S].sum())
    sets, info = est.placebo_sets_matched(don, "major", "15", 3, n_random, aux, "k19", target,
                                          RATIO)
    ri = est.group_ri(w, "S", sets, ["E"], ["DS", "RS"])
    c95 = est.ri_interval_exact(ri["est"], ri["placebo"], 0.05)
    c90 = est.ri_interval_exact(ri["est"], ri["placebo"], 0.10)
    rec.update({"k19_group": target, "b3_m": ri["est"], "p3_m": ri["p"],
                "p3_m_plus1": ri["p_plus1"], "n_placebo_m": ri["n_placebo"],
                "n_sep_m": ri.get("n_separated", 0), "lo95_m": c95[0], "hi95_m": c95[1],
                "lo90_m": c90[0], "hi90_m": c90[1], "n_same_m": info["n_same"],
                "n_random_m": info["n_random"], "candidates_m": info["candidates"],
                "plac_sd_m": float(np.std(ri["placebo"])) if len(ri["placebo"]) else np.nan})
    return rec


def h4_replay(lay, sc: dict, rng: np.random.Generator, aux: np.random.Generator,
              n_sets: int = 2000, min_emp: float = 50_000) -> dict:
    """One H4 replication: replays h4_rep's use of `rng` (outcome, 2,000 donor triples) and its
    fit (for the replay check), then fits with size-matched triples drawn from `aux`."""
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_sim as sim
    d = sim.h4_outcome(lay, sc["outcome"], sc["beta4"], rng)
    don = d.index[(d.emp19 >= min_emp) & ~d.index.isin(lay.exclude)]
    pos = {o: i for i, o in enumerate(d.index)}
    trip = np.array([[pos[x] for x in rng.choice(don, 3, replace=False)] for _ in range(n_sets)])
    f0 = est.h4_fast(d, sc["outcome"], lay.group, trip, cpi=lay.cpi)
    G = float(d.loc[lay.group, "emp19"].sum())
    tm, info = est.donor_triples_matched(d, lay.exclude, min_emp, n_sets, aux, G, RATIO)
    T = np.array([[pos[x] for x in t] for t in tm])
    f = est.h4_fast(d, sc["outcome"], lay.group, T, cpi=lay.cpi)
    return {"b4": f0["est"], "p4": f0["p"], "lo95": f0["ci95"][0], "hi95": f0["ci95"][1],
            "b4_m": f["est"], "p4_m": f["p"], "p4_m_plus1": f["p_plus1"],
            "lo95_m": f["ci95"][0], "hi95_m": f["ci95"][1], "lo90_m": f["ci90"][0],
            "hi90_m": f["ci90"][1], "plac_sd_m": float(np.std(f["placebo"])),
            "plac_mean_m": float(np.mean(f["placebo"])), "n_trip_m": info["n_found"],
            "candidates_m": info["candidates"]}


_CHECK = {"h3": ("b1", "b3", "K19", "K24", "K_soft"), "h4": ("b4", "p4", "lo95", "hi95")}
_CHECK_FULL = {"v_p3_ri": "p3_ri", "v_lo95_3": "lo95_3", "v_hi95_3": "hi95_3", "v_b_pre": "b_pre"}


class ReplayMismatch(RuntimeError):
    pass


def _verify(part: str, rec: dict, first: pd.Series) -> None:
    for c in _CHECK[part]:
        a, b = rec[c], first[c]
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            raise ReplayMismatch(f"{c}: replay {a!r} != stored {b!r}")
    for c, s in _CHECK_FULL.items():
        if c in rec:
            a, b = rec[c], first[s]
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                raise ReplayMismatch(f"{s}: replay {a!r} != stored {b!r}")


def run(part: str, name: str, reps: int | None = None, write: bool = True) -> Path | None:
    p1 = "h1" if part == "h3" else "h4"
    sc = DR.scenario(p1, name)
    first = pd.read_parquet(DR.OUT / f"mc_{name}.parquet")
    reps = reps or len(first)
    rng = np.random.default_rng(sc["seed"])
    aux = np.random.default_rng([*sc["seed"], AUX])
    lay = DR.layout_for(p1, sc)
    tr = DR.truth(p1, sc, lay)
    path = OUT / f"rc_{name}.parquet"
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i in range(reps):
        DR.mem_check()
        if part == "h3":
            r = h3_replay(lay, sc, rng, aux, i < VERIFY_FULL)
        else:
            r = h4_replay(lay, sc, rng, aux)
        _verify(part, r, first.iloc[i])
        rows.append({"scenario": name, "rep": i, **tr, **r})
        if write and ((i + 1) % 50 == 0 or i + 1 == reps):
            pd.DataFrame(rows).to_parquet(path)
            log(f"{name}: {i + 1}/{reps} {time.time() - t0:.0f}s replay ok "
                f"peak {DR.peak_rss_gb():.2f} GB")
    return path if write else None


# =========================================================================== scheduler

def all_jobs() -> list[tuple[str, str]]:
    h3 = [s["name"] for s in DR.SCENARIOS["h1"]]
    h3 = sorted(h3, key=lambda n: (0 if "large" in n else 1, n))       # longest first
    return [("h3", n) for n in h3] + [("h4", s["name"]) for s in DR.SCENARIOS["h4"]]


def sched(cores: list[int]) -> None:
    jobs = [j for j in all_jobs() if not _done(j[1])]
    log(f"sched: {len(jobs)} jobs on cores {cores}")
    running: dict[int, tuple] = {}
    py = sys.executable
    while jobs or running:
        for c, (p, j, nm) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[c]
                log(f"sched: {nm} exit {rc} (core {c})")
                if rc != 0:
                    log("sched: a job failed; no new jobs are started")
                    jobs = []
        free = [c for c in cores if c not in running]
        while jobs and free:
            if DR.mem_available_gb() < DR.MIN_MEM_GB:
                log("sched: MemAvailable < 40 GB; no new jobs are started")
                jobs = []
                break
            c = free.pop(0)
            part, nm = jobs.pop(0)
            env = {**os.environ, "P2_CORE": str(c)}
            p = subprocess.Popen(["taskset", "-c", str(c), py, "-m",
                                  "ailabor.analysis.p2_recheck", "run", "--part", part,
                                  "--scenario", nm], env=env)
            running[c] = (p, (part, nm), nm)
            log(f"sched: started {nm} on core {c}")
        time.sleep(5)
    log("sched: done")


def _done(name: str) -> bool:
    f = OUT / f"rc_{name}.parquet"
    return f.exists() and len(pd.read_parquet(f, columns=["rep"])) == 2000


# =========================================================================== summary

def _rate(x) -> dict:
    x = np.asarray(x, bool)
    p = float(x.mean())
    return {"rate": p, "mcse": float(np.sqrt(max(p * (1 - p), 1e-12) / len(x)))}


def _det(lo, hi, s: float) -> np.ndarray:
    """Rejection of 'estimand = 0' when the estimand is s, from null replications whose intervals
    are given in estimand-centred units (exact shift)."""
    return (np.asarray(lo) + s > 0) | (np.asarray(hi) + s < 0)


def _bias(x, t) -> dict:
    r = DR._bias(x, t)
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()}


def power_rule(lo, hi, mde: float) -> dict:
    """DESIGN 10.1: power at +-mde (estimand units) >= 0.80 for both signs."""
    up, dn = _rate(_det(lo, hi, mde)), _rate(_det(lo, hi, -mde))
    return {"mde_prov": mde, "power_plus": up, "power_minus": dn,
            "usable": bool(min(up["rate"], dn["rate"]) >= POWER_MIN)}


def summarize_h3() -> dict:
    from ailabor.analysis import p2_power9 as P9
    res: dict = {"scenarios": {}, "power_rule": {}, "rule9": {}, "first_run_power_rule": {}}
    for sc in DR.SCENARIOS["h1"]:
        g = pd.read_parquet(OUT / f"rc_{sc['name']}.parquet")
        b3 = sc["beta3"]
        r = {"reps": len(g), "bias": _bias(g.b3_m, b3)}
        c = DR._cover(g.lo95_m, g.hi95_m, b3)
        r.update({"cover95": c, "cover95_mcse": DR._mcse(c, len(g)),
                  "cover95_ok": DR._in(c, DR.CRITERIA["cover95"]),
                  "cover90": DR._cover(g.lo90_m, g.hi90_m, b3),
                  "reject": _rate(g.p3_m <= 0.05),
                  "nan_share": float(np.mean(~np.isfinite(g.b3_m))),
                  "n_placebo_min_median_max": [float(g.n_placebo_m.min()),
                                               float(g.n_placebo_m.median()),
                                               float(g.n_placebo_m.max())],
                  "n_same_median": float(g.n_same_m.median()),
                  "n_random_min": float(g.n_random_m.min()),
                  "n_sep_median": float(g.n_sep_m.median()),
                  "plac_sd_median": float(np.nanmedian(g.plac_sd_m)),
                  "median_w95_delta": float(np.nanmedian(g.hi95_m - g.lo95_m) / DR.D1)})
        if b3 == 0:
            sz = float(np.mean(g.p3_m <= 0.05))
            r.update({"size": sz, "size_mcse": DR._mcse(sz, len(g)),
                      "size_ok": DR._in(sz, DR.CRITERIA["size"])})
        res["scenarios"][sc["name"]] = r
    for cell in ("large_phi1", "large_phi3", "small_phi1", "small_phi3"):
        s, f = cell.split("_")
        g = pd.read_parquet(OUT / f"rc_h1_{s}_{f}_b1+0D.parquet")
        g1 = pd.read_parquet(DR.OUT / f"mc_h1_{s}_{f}_b1+0D.parquet")
        mde = MDE_PROV["H3"].get(cell, 1.1)
        pr = power_rule(g.lo95_m, g.hi95_m, mde)
        pr["in_rule"] = cell in MDE_PROV["H3"]
        for sg, nm in ((1, "+1"), (-1, "-1")):
            gp = pd.read_parquet(OUT / f"rc_h1_{s}_{f}_b3{nm}.parquet")
            pr[f"planted_{nm}_reject"] = _rate(gp.p3_m <= 0.05)
        res["power_rule"][cell] = pr
        res["first_run_power_rule"][cell] = power_rule(g1.lo95_3, g1.hi95_3, mde)
        rc = P9.ri_curve(g, "b3_m", "lo95_m", "hi95_m", DR.D1, "lo90_m", "hi90_m")
        rc["power_grid_beyond"] = {f"{m:g}D": _rate(_det(g.lo95_m, g.hi95_m, m * DR.D1))
                                   for m in (3, 4, 6, 8, 12)}
        res["rule9"][cell] = rc
    use = [res["power_rule"][c]["usable"] for c in MDE_PROV["H3"]]
    res["power_usable"] = bool(all(use))
    return res


def summarize_h4() -> dict:
    from ailabor.analysis import p2_power9 as P9
    res: dict = {"scenarios": {}, "power_rule": {}, "rule9": {}, "first_run_power_rule": {},
                 "J_g": {}}
    for sc in DR.SCENARIOS["h4"]:
        g = pd.read_parquet(OUT / f"rc_{sc['name']}.parquet")
        J = DR.h4_J(sc)
        t = sc["beta4"] + J
        r = {"reps": len(g), "J_g": J, "truth": t, "bias": _bias(g.b4_m, t)}
        c = DR._cover(g.lo95_m, g.hi95_m, t)
        r.update({"cover95": c, "cover95_mcse": DR._mcse(c, len(g)),
                  "cover95_ok": DR._in(c, DR.CRITERIA["cover95"]),
                  "cover90": DR._cover(g.lo90_m, g.hi90_m, t),
                  "reject_vs_0": _rate(g.p4_m <= 0.05),
                  "plac_sd_mean": float(g.plac_sd_m.mean()),
                  "plac_mean_mean": float(g.plac_mean_m.mean()),
                  "n_trip_min": float(g.n_trip_m.min()),
                  "median_w95_delta": float(np.median(g.hi95_m - g.lo95_m)
                                            / P9.D_H4[sc["outcome"]])})
        if sc["beta4"] == 0:
            sz = float(np.mean(_det(g.lo95_m - J, g.hi95_m - J, 0.0)))
            r.update({"size": sz, "size_mcse": DR._mcse(sz, len(g)),
                      "size_ok": DR._in(sz, DR.CRITERIA["size"])})
        res["scenarios"][sc["name"]] = r
    for test, cells in (("H4a", MDE_PROV["H4a"]), ("H4b", MDE_PROV["H4b"])):
        for cell, mde in cells.items():
            o, sd = cell.split("_sd")
            g = pd.read_parquet(OUT / f"rc_h4_{o}_sd{sd}_b+0D.parquet")
            g1 = pd.read_parquet(DR.OUT / f"mc_h4_{o}_sd{sd}_b+0D.parquet")
            J = DR.h4_J(DR.scenario("h4", f"h4_{o}_sd{sd}_b+0D"))
            res["J_g"][cell] = J
            res["power_rule"][cell] = power_rule(g.lo95_m - J, g.hi95_m - J, mde)
            res["first_run_power_rule"][cell] = power_rule(g1.lo95 - J, g1.hi95 - J, mde)
            D = P9.D_H4[o]
            rc = P9.ri_curve(g, "b4_m", "lo95_m", "hi95_m", D, "lo90_m", "hi90_m", offset=J)
            rc["power_grid_beyond"] = {f"{m:g}D": _rate(_det(g.lo95_m - J, g.hi95_m - J, m * D))
                                       for m in (3, 4, 6, 8, 12)}
            res["rule9"][cell] = rc
        res[f"{test}_power_usable"] = bool(all(res["power_rule"][c]["usable"] for c in cells))
    return res


def summarize() -> dict:
    rec = {"criteria": DR.CRITERIA, "power_min": POWER_MIN, "mde_prov": MDE_PROV,
           "ratio": RATIO, "H3": summarize_h3(), "H4": summarize_h4(),
           "note": "simulated only; rules fixed before running in DESIGN.md section 10"}
    rec["fallbacks"] = {"H3_descriptive": not rec["H3"]["power_usable"],
                        "H4a_descriptive": not rec["H4"]["H4a_power_usable"],
                        "H4b_descriptive": not rec["H4"]["H4b_power_usable"]}
    rec["fallbacks"]["H4_descriptive"] = (rec["fallbacks"]["H4a_descriptive"]
                                          and rec["fallbacks"]["H4b_descriptive"])
    DR.REPORT.mkdir(parents=True, exist_ok=True)
    (DR.REPORT / "recheck.json").write_text(json.dumps(rec, indent=1, default=DR._js))
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--part", required=True, choices=("h3", "h4"))
    r.add_argument("--scenario", required=True)
    s = sub.add_parser("sched")
    s.add_argument("--cores", default="15,16,17,18,19")
    p = sub.add_parser("probe")
    p.add_argument("--part", required=True, choices=("h3", "h4"))
    p.add_argument("--reps", type=int, default=10)
    sub.add_parser("summarize")
    a = ap.parse_args(argv)
    if a.cmd == "sched":
        sched([int(c) for c in a.cores.split(",")])
        return
    rec = DR.check_compute(DR.CORE)
    log(f"compute check passed: {rec}")
    DR.pin(DR.CORE)
    DR.start_watchdog()
    if a.cmd == "run":
        run(a.part, a.scenario)
    elif a.cmd == "probe":
        nm = "h1_large_phi3_b1+0D" if a.part == "h3" else "h4_emp_sd0.2_b+0D"
        t0 = time.time()
        run(a.part, nm, a.reps, write=False)
        dt = time.time() - t0
        log(f"probe {a.part} {nm}: {a.reps} reps {dt:.1f}s ({dt / a.reps:.3f} s/rep incl. "
            f"setup and {min(a.reps, VERIFY_FULL)} full replay checks), "
            f"peak {DR.peak_rss_gb():.2f} GB")
    else:
        summarize()


if __name__ == "__main__":
    main()
