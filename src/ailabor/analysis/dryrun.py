"""Paper 2 dry run on SIMULATED outcomes and SIMULATED layouts (preregistration/p2_new_work.md,
section 13; design note papers/p2_new_work/analysis/dryrun/DESIGN.md).

No Paper 2 data file is opened. Compute rules (author, 2026-10-29): one core (default 16, pinned
here and by taskset), single-threaded BLAS, and before anything runs at least 3 cores idle
machine-wide and MemAvailable >= 40 GB; a watchdog stops the run if MemAvailable falls below
40 GB. Logs go to logs/.

Commands:
  guard -- CMD...              check the compute rules, then run CMD pinned to the core
  time --reps R                time R replications of every part; project the full run
  mc --part P --scenario S --reps R
                               Monte Carlo replications of one scenario (P = h1, h2, h4, s5)
  report                       every estimator once, end to end, on simulated data
  summarize                    checks 1-5 against the pass criteria (after the full run)
Outputs: data/interim/p2/dryrun (replications), papers/p2_new_work/analysis/dryrun (summaries).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("P2_DRYRUN_OUT", ROOT / "data" / "interim" / "p2" / "dryrun"))
REPORT = Path(os.environ.get("P2_DRYRUN_REPORT",
                             ROOT / "papers" / "p2_new_work" / "analysis" / "dryrun"))
LOGS = ROOT / "logs"
CORE = int(os.environ.get("P2_CORE", "16"))
MIN_IDLE = 3
MIN_MEM_GB = 40.0
BASE_SEED = 20261029

# =========================================================================== compute guard


def _cpu_times() -> dict[int, tuple[int, int]]:
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                v = list(map(int, line.split()[1:]))
                out[int(line.split()[0][3:])] = (v[3] + v[4], sum(v))
    return out


def idle_cores(seconds: float = 2.0, busy_max: float = 0.25, exclude: set | None = None) -> int:
    """Cores machine-wide whose busy share over `seconds` is below busy_max (cores in `exclude`,
    e.g. the one this run will use, are not counted)."""
    a = _cpu_times()
    time.sleep(seconds)
    b = _cpu_times()
    n = 0
    for c, (i1, t1) in b.items():
        if exclude and c in exclude:
            continue
        i0, t0 = a.get(c, (i1, t1))
        dt = t1 - t0
        if dt <= 0 or 1 - (i1 - i0) / dt < busy_max:
            n += 1
    return n


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    return float("nan")


class ComputeRuleError(RuntimeError):
    pass


def check_compute(core: int = CORE) -> dict:
    """Author rule 2026-10-29: at least MIN_IDLE cores idle machine-wide besides the run's core,
    MemAvailable >= MIN_MEM_GB, and the core must be idle itself. Raises otherwise."""
    if core not in os.sched_getaffinity(0) and core >= os.cpu_count():
        raise ComputeRuleError(f"core {core} does not exist")
    a = _cpu_times()
    time.sleep(2.0)
    b = _cpu_times()
    busy = {}
    for c, (i1, t1) in b.items():
        i0, t0 = a.get(c, (i1, t1))
        dt = t1 - t0
        busy[c] = 0.0 if dt <= 0 else 1 - (i1 - i0) / dt
    idle = sum(1 for c, v in busy.items() if c != core and v < 0.25)
    mem = mem_available_gb()
    rec = {"core": core, "core_busy": round(busy.get(core, float("nan")), 3),
           "idle_cores_other": idle, "mem_available_gb": round(mem, 1)}
    if busy.get(core, 1.0) >= 0.25:
        raise ComputeRuleError(f"core {core} is busy ({busy.get(core):.0%}); {rec}")
    if idle < MIN_IDLE:
        raise ComputeRuleError(f"only {idle} other idle cores (< {MIN_IDLE}); {rec}")
    if mem < MIN_MEM_GB:
        raise ComputeRuleError(f"MemAvailable {mem:.1f} GB < {MIN_MEM_GB} GB; {rec}")
    return rec


def pin(core: int = CORE) -> None:
    os.sched_setaffinity(0, {core})
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:  # pragma: no cover
        pass


class MemoryStop(RuntimeError):
    pass


def mem_check() -> None:
    m = mem_available_gb()
    if m < MIN_MEM_GB:
        raise MemoryStop(f"MemAvailable {m:.1f} GB < {MIN_MEM_GB} GB; stopping")


def start_watchdog(every: float = 10.0) -> None:
    """Stop the process group if MemAvailable falls below MIN_MEM_GB."""
    def watch():
        while True:
            m = mem_available_gb()
            if m < MIN_MEM_GB:
                print(f"MEMORY WATCHDOG: MemAvailable {m:.1f} GB < {MIN_MEM_GB} GB; stopping",
                      file=sys.stderr, flush=True)
                os.killpg(os.getpgrp(), signal.SIGTERM)
            time.sleep(every)
    threading.Thread(target=watch, daemon=True).start()


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def log(msg: str, name: str = "p2_dryrun.log") -> None:
    LOGS.mkdir(exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGS / name, "a") as f:
        f.write(line + "\n")


# =========================================================================== scenarios

D1 = float(np.log(1.25))
SCENARIOS: dict[str, list[dict]] = {"h1": [], "h2": [], "h4": [], "s5": []}
for size in ("large", "small"):
    for phi in (1.0, 3.0):
        for m in (0, 1, -1, 2, -2):                       # beta_1 in {0, +-D, +-2D}, beta_3 = 0
            SCENARIOS["h1"].append({"size": size, "phi": phi, "beta1": m * D1, "beta3": 0.0,
                                    "name": f"h1_{size}_phi{phi:g}_b1{m:+d}D"})
        for b3, nm in ((D1, "+D"), (-D1, "-D"), (1.0, "+1"), (-1.0, "-1")):   # beta_3, beta_1 = 0
            SCENARIOS["h1"].append({"size": size, "phi": phi, "beta1": 0.0, "beta3": b3,
                                    "name": f"h1_{size}_phi{phi:g}_b3{nm}"})
for n_new in (300, 100):
    for acc in (0.4, 0.6, 0.8):
        for th in (0.0, 0.05, -0.05, 0.10, -0.10, 0.20, -0.20):
            SCENARIOS["h2"].append({"n_new": n_new, "kappa": acc, "theta_true": th,
                                    "name": f"h2_n{n_new}_k{acc:g}_th{th:+.2f}"})
for outcome, delta, sds in (("emp", 0.05, (0.10, 0.20)), ("wage", 0.03, (0.05, 0.10))):
    for sd in sds:
        for m in (0, 1, -1, 2, -2):
            SCENARIOS["h4"].append({"outcome": outcome, "sd": sd, "beta4": m * delta,
                                    "name": f"h4_{outcome}_sd{sd:g}_b{m:+d}D"})
for dgp in ("ts", "rw"):
    for m in (0, 1, -1, 2, -2):
        SCENARIOS["s5"].append({"dgp": dgp, "brk": m * 0.05, "name": f"s5_{dgp}_b{m:+d}D"})
PARTS = list(SCENARIOS)
for _p, _l in SCENARIOS.items():
    for _i, _s in enumerate(_l):
        _s["seed"] = [BASE_SEED, PARTS.index(_p), _i]      # numpy SeedSequence entropy
REPS = {"h1": 2000, "h2": 2000, "h4": 2000, "s5": 2000}   # author decision 2026-10-29 (PR #90)


def scenario(part: str, name: str) -> dict:
    for s in SCENARIOS[part]:
        if s["name"] == name:
            return s
    raise KeyError(name)


# =========================================================================== replications

def h1_rep(lay, sc: dict, rng: np.random.Generator, perms: int = 999, n_random: int = 2000,
           draws: int = 50) -> dict:
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_sim as sim
    out = sim.h1_outcome(lay, sc["beta1"], sc["beta3"], sc["phi"], rng)
    o = lay.occ
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    r1 = est.ppml_twosample(w, ["E"])
    perm = est.permutation_p(w, "E", rng, perms)
    r3 = est.ppml_twosample(w, ["E", "S", "DS", "RS"])
    donors = o[(o.S == 0) & (o.DS == 0) & (o.RS == 0)][["occ", "major"]]
    sets = est.placebo_sets(donors, "major", "15", 3, n_random, rng)
    ri = est.group_ri(w, "S", sets, ["E"], ["DS", "RS"])
    ci_ri = est.ri_interval_exact(ri["est"], ri["placebo"], 0.05)
    # pre-trend with the 2009 crosswalk allocation draws (no pre-trend planted)
    alloc = lay.meta.setdefault("allocator", est.Allocator(lay.xwalk, o.occ))
    pres = []
    for _ in range(draws):
        al = alloc.draw(out["c09"], rng)
        pres.append(sim.h1_wide(lay, al.k.to_numpy(), al.n.to_numpy(), out["k19"], lay.n[2019]))
    pre = est.pretrend(pres, "E")
    gate = est.wording_gate(pre, r1["E"]["ci95"])
    return {"b1": r1["E"]["est"], "se1": r1["E"]["se"], "p1": r1["E"]["p"],
            "lo95_1": r1["E"]["ci95"][0], "hi95_1": r1["E"]["ci95"][1],
            "lo90_1": r1["E"]["ci90"][0], "hi90_1": r1["E"]["ci90"][1],
            "p1_perm": perm["p"], "n_zero": r1["n_zero"],
            "b1_h3": r3["E"]["est"], "b3": r3["S"]["est"], "se3_cr1": r3["S"]["se"],
            "p3_ri": ri["p"], "p3_ri_plus1": ri["p_plus1"], "n_placebo": ri["n_placebo"],
            "n_sep": ri.get("n_separated", 0),
            "lo95_3": ci_ri[0], "hi95_3": ci_ri[1],
            "b_ds": r3["DS"]["est"], "b_rs": r3["RS"]["est"],
            "K19": int(out["k19"].sum()), "K24": int(out["k24"].sum()),
            "K_soft": int(out["k19"][o.S.to_numpy() == 1].sum()),
            "b_pre": pre["est"], "se_pre": pre["se"], "p_pre": pre["p"],
            "pre_between_sd": pre["between_sd"], "gate": gate}


def h2_rep(lay, sc: dict, shift: float, rng: np.random.Generator) -> dict:
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_secondary as sec
    from ailabor.analysis import p2_sim as sim
    out = sim.h2_outcome(lay, shift, sc["kappa"], rng)
    r = {}
    for nm, prim in (("prim", True), ("all", False)):
        y, new, occ = sim.h2_arrays(lay, out, prim)
        f = est.within_gap(y, new, occ)
        r.update({f"th_{nm}": f["est"], f"se_{nm}": f["se"], f"se1_{nm}": f["se_cr1"],
                  f"p_{nm}": f["p"], f"lo95_{nm}": f["ci95"][0], f"hi95_{nm}": f["ci95"][1],
                  f"lo90_{nm}": f["ci90"][0], f"hi90_{nm}": f["ci90"][1], f"G_{nm}": f["G"],
                  f"N_{nm}": f["N"]})
    r["kappa_obs"] = sec.cohen_kappa(np.concatenate([out["true_new"], out["true_comp"]]),
                                     np.concatenate([out["rated_new"], out["rated_comp"]]))
    return r


def h4_rep(lay, sc: dict, rng: np.random.Generator, n_sets: int = 2000) -> dict:
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_sim as sim
    d = sim.h4_outcome(lay, sc["outcome"], sc["beta4"], rng)
    don = d.index[(d.emp19 >= 50_000) & ~d.index.isin(lay.exclude)]
    pos = {o: i for i, o in enumerate(d.index)}
    trip = np.array([[pos[x] for x in rng.choice(don, 3, replace=False)] for _ in range(n_sets)])
    f = est.h4_fast(d, sc["outcome"], lay.group, trip, cpi=lay.cpi)
    return {"b4": f["est"], "p4": f["p"], "p4_plus1": f["p_plus1"], "lo95": f["ci95"][0],
            "hi95": f["ci95"][1], "lo90": f["ci90"][0], "hi90": f["ci90"][1],
            "plac_sd": float(np.std(f["placebo"]))}


def s5_rep(sc: dict, rng: np.random.Generator, fixedb_reps: int = 20000) -> dict:
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_sim as sim
    y = sim.s5_series(sc["dgp"], sc["brk"], rng)
    r = est.s5_branches(y, 0.05, fixedb_reps=fixedb_reps)
    return {"ts_est": r["ts"]["est"], "ts_lo95": r["ts"]["ci95"][0], "ts_hi95": r["ts"]["ci95"][1],
            "rw_est": r["rw"]["est"], "rw_lo95": r["rw"]["ci95"][0], "rw_hi95": r["rw"]["ci95"][1],
            "branch": r["pretest"]["branch"], "adf_p": r["pretest"]["adf_p"],
            "kpss_p": r["pretest"]["kpss_p"], "matters": r["matters"]["classification"]}


def layout_for(part: str, sc: dict):
    from ailabor.analysis import p2_sim as sim
    if part == "h1":
        return sim.h1_layout(2, sc["size"])
    if part == "h2":
        lay = sim.h2_layout(sc["n_new"])
        return lay
    if part == "h4":
        return sim.h4_layout(4, sd_emp=sc["sd"] if sc["outcome"] == "emp" else 0.10,
                             sd_wage=sc["sd"] if sc["outcome"] == "wage" else 0.05)
    return None


def truth(part: str, sc: dict, lay) -> dict:
    from ailabor.analysis import p2_sim as sim
    if part == "h1":
        return {"b1": sc["beta1"], "b3": sc["beta3"]}
    if part == "h2":
        shift = sim.h2_shift_for(lay, sc["theta_true"])
        return {"shift": shift, "theta_true": sc["theta_true"],
                "theta_rated_prim": sc["kappa"] * sim.h2_truth(lay, shift, True),
                "theta_rated_all": sc["kappa"] * sim.h2_truth(lay, shift, False)}
    if part == "h4":
        return {"b4": sc["beta4"], "b4_estimand": sc["beta4"] + h4_J(sc, lay)}
    return {"brk": sc["brk"]}


def h4_J(sc: dict, lay=None) -> float:
    """The aggregation term J_g of the H4 estimand for the scenario's layout (DESIGN.md section
    10.4, reporting correction of 2026-11-02): the target of beta4_hat is beta4 + J_g."""
    from ailabor.analysis import p2_sim as sim
    lay = lay if lay is not None else layout_for("h4", sc)
    return float(sim.h4_aggregation_term(lay, sc["outcome"])["J"])


def run_reps(part: str, sc: dict, reps: int, rng: np.random.Generator, lay=None, tr=None,
             **kw) -> list[dict]:
    lay = lay if lay is not None else layout_for(part, sc)
    tr = tr if tr is not None else truth(part, sc, lay)
    rows = []
    for i in range(reps):
        mem_check()
        if part == "h1":
            r = h1_rep(lay, sc, rng, **kw)
        elif part == "h2":
            r = h2_rep(lay, sc, tr["shift"], rng)
        elif part == "h4":
            r = h4_rep(lay, sc, rng, **kw)
        else:
            r = s5_rep(sc, rng, **kw)
        rows.append({"scenario": sc["name"], "rep": i, **tr, **r})
    return rows


def mc(part: str, name: str, reps: int) -> Path:
    sc = scenario(part, name)
    rng = np.random.default_rng(sc["seed"])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"mc_{name}.parquet"
    t0 = time.time()
    lay = layout_for(part, sc)
    tr = truth(part, sc, lay)
    rows = []
    chunk = 25
    for start in range(0, reps, chunk):
        rows += run_reps(part, sc, min(chunk, reps - start), rng, lay, tr)
        pd.DataFrame(rows).assign(rep=range(len(rows))).to_parquet(path)
        log(f"{name}: {len(rows)}/{reps} {time.time() - t0:.0f}s peak {peak_rss_gb():.2f} GB")
    return path


# =========================================================================== timing

def time_parts(reps: int) -> dict:
    """Time `reps` replications of one representative scenario per part (the costliest settings:
    H1 large layout with phi = 3; H2 with 300 new tasks; H4 employment; S5 random walk), plus
    layout and truth setup, and project the full run (REPS replications of every scenario) on one
    core and on six."""
    res = {}
    picks = {"h1": "h1_large_phi3_b1+0D", "h2": "h2_n300_k0.6_th+0.10",
             "h4": "h4_emp_sd0.1_b+0D", "s5": "s5_rw_b+0D"}
    for part, name in picks.items():
        sc = scenario(part, name)
        rng = np.random.default_rng([*sc["seed"], 999])   # timing stream, not a scenario stream
        t0 = time.time()
        lay = layout_for(part, sc)
        tr = truth(part, sc, lay)
        if part == "s5":
            s5_rep(sc, rng)                                # builds the fixed-b cache once
        t1 = time.time()
        run_reps(part, sc, reps, rng, lay, tr)
        t2 = time.time()
        per = (t2 - t1) / reps
        n_sc = len(SCENARIOS[part])
        res[part] = {"scenario": name, "setup_s": round(t1 - t0, 2), "per_rep_s": round(per, 4),
                     "scenarios": n_sc, "reps": REPS[part],
                     "core_hours": round(n_sc * (REPS[part] * per + (t1 - t0)) / 3600, 3),
                     "peak_rss_gb_so_far": round(peak_rss_gb(), 2)}
        log(f"time {part}: {res[part]}", "p2_dryrun_timing.log")
    tot = sum(r["core_hours"] for r in res.values())
    # jobs are whole scenarios; six cores run them in parallel (longest-first packing)
    jobs = sorted([res[p]["core_hours"] / res[p]["scenarios"] for p in res
                   for _ in range(res[p]["scenarios"])], reverse=True)
    loads = [0.0] * 6
    for j in jobs:
        loads[loads.index(min(loads))] += j
    proj = {"core_hours_total": round(tot, 2), "wall_hours_6_cores": round(max(loads), 2),
            "peak_rss_gb_one_process": round(peak_rss_gb(), 2),
            "peak_rss_gb_6_processes": round(6 * peak_rss_gb(), 2), "reps_timed": reps}
    log(f"projection: {proj}", "p2_dryrun_timing.log")
    return {"parts": res, "projection": proj}


# =========================================================================== report

def report() -> dict:
    """One end-to-end pass of every estimator on simulated data at the planted margins (the
    section 13 check 8 shape check waits for the real layout)."""
    from ailabor.analysis import p2_estimators as est
    from ailabor.analysis import p2_secondary as sec
    from ailabor.analysis import p2_sim as sim
    rng = np.random.default_rng([BASE_SEED, 99])
    lay = sim.h1_layout(2, "large")
    sc = {"beta1": D1, "beta3": D1, "phi": 3.0}
    out = sim.h1_outcome(lay, sc["beta1"], sc["beta3"], sc["phi"], rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    long = sim.h1_long(lay, out)
    rec = {"h1_fepois": est.ppml_fepois(long, ["E"], 2024)["E"],
           "h1_fast": est.ppml_twosample(w, ["E"])["E"],
           "h1_perm": est.permutation_p(w, "E", rng, 999),
           "h1_terciles": est.level_by_tercile(w)}
    r = h1_rep(lay, {**sc, "size": "large"}, rng)
    rec["h1_rep"] = r
    lay2 = sim.h2_layout(300)
    shift = sim.h2_shift_for(lay2, -0.10)
    o2 = sim.h2_outcome(lay2, shift, 0.6, rng)
    y, new, occ = sim.h2_arrays(lay2, o2, True)
    rec["h2"] = est.within_gap(y, new, occ)
    rec["h2_pyfixest"] = est.within_gap_pyfixest(pd.DataFrame({"x": y, "is_new": new, "occ": occ}))
    lay4 = sim.h4_layout(4)
    d4 = sim.h4_outcome(lay4, "emp", 0.05, rng)
    trip = est.donor_triples(d4, lay4.exclude, 50_000, 2000, rng)
    f4 = est.h4_fit(d4, "emp", lay4.group, trip, cpi=lay4.cpi)
    rec["h4"] = {k: v for k, v in f4.items() if k != "placebo"}
    rec["s5"] = est.s5_branches(sim.s5_series("ts", 0.05, rng), 0.05)
    ps = [rec["h1_fast"]["p"], rec["h2"]["p"]]
    rec["holm"] = est.holm(ps).tolist()
    rec["labels"] = [est.label(p, ci, d) for p, ci, d in
                     zip(rec["holm"], [rec["h1_fast"]["ci90"], rec["h2"]["ci90"]], [D1, 0.10])]
    rec["shelter_pct"] = est.h2_shelter(rec["h2"]["est"])
    rec["h4_dollars"] = est.h4_dollars(1_706_910, 116_200, rec["h4"]["est"], 0.0)
    rec["nu"] = sec.nu_rate(out["k24"], lay.n[2024], 4.5)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "report_simulated.json").write_text(json.dumps(rec, indent=1, default=_js))
    return rec


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (tuple, set)):
        return list(x)
    return str(x)


# =========================================================================== summary

CRITERIA = {   # DESIGN.md; section 13 numbers, and those the author accepted 2026-10-29 (PR #90)
    "bias_mcse": 2.0,          # |bias| <= 2 Monte Carlo se ("within simulation error")
    "cover95": (0.93, 0.97),   # checks 1 and 3
    "size": (0.04, 0.06),      # checks 1 and 2 (randomisation tests at beta = 0)
    "s5_cover95": (0.90, 0.98),  # check 5
    "s5_agree": 0.80,          # check 5: classification agrees with the planted truth
}


def _mcse(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 1e-12) / n))


def _cover(lo, hi, t) -> float:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((lo[ok] <= t) & (t <= hi[ok]))) if ok.any() else float("nan")


def _bias(x, t) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {"bias": float("nan"), "mcse": float("nan"), "ok": False, "n_finite": len(x)}
    b = float(x.mean() - t)
    m = float(x.std(ddof=1) / np.sqrt(len(x)))
    return {"bias": b, "mcse": m, "ok": abs(b) <= CRITERIA["bias_mcse"] * m,
            "n_finite": len(x), "sd": float(x.std(ddof=1))}


def _in(v, band) -> bool:
    return bool(np.isfinite(v) and band[0] <= v <= band[1])


def summarize_part(part: str, g: pd.DataFrame) -> dict:
    """Statistics of one scenario's replications against its truth and the criteria."""
    from ailabor.analysis import p2_estimators as est
    sc = scenario(part, g.scenario.iloc[0])
    n = len(g)
    r: dict = {"reps": n}
    if part == "h1":
        b1, b3 = sc["beta1"], sc["beta3"]
        r["b1"] = _bias(g.b1, b1)
        c = _cover(g.lo95_1, g.hi95_1, b1)
        r["b1"].update({"cover95": c, "cover95_ok": _in(c, CRITERIA["cover95"]),
                        "cover90": _cover(g.lo90_1, g.hi90_1, b1),
                        "mean_se": float(g.se1.mean()),
                        "reject_t": float(np.mean(g.p1 < 0.05)),
                        "reject_perm": float(np.mean(g.p1_perm <= 0.05))})
        r["b3"] = _bias(g.b3, b3)
        c3 = _cover(g.lo95_3, g.hi95_3, b3)
        r["b3"].update({"cover95_ri": c3, "cover95_ok": _in(c3, CRITERIA["cover95"]),
                        "reject_ri": float(np.mean(g.p3_ri <= 0.05)),
                        "reject_ri_plus1": float(np.mean(g.p3_ri_plus1 <= 0.05)),
                        "nan_share": float(np.mean(~np.isfinite(g.b3))),
                        "mean_n_separated": float(g.n_sep.mean()),
                        "n_separated_min_median_max": [float(g.n_sep.min()),
                                                       float(g.n_sep.median()),
                                                       float(g.n_sep.max())]})
        if b1 == 0:
            sz = r["b1"]["reject_perm"]
            r["b1"].update({"size_perm": sz, "size_mcse": _mcse(sz, n),
                            "size_ok": _in(sz, CRITERIA["size"]),
                            "mde": est.mde(float(g.se1.mean())),
                            "mde_mc_sd": est.mde(float(g.b1.std(ddof=1)))})
        if b3 == 0:
            sz = r["b3"]["reject_ri"]
            r["b3"].update({"size_ri": sz, "size_mcse": _mcse(sz, n),
                            "size_ok": _in(sz, CRITERIA["size"]),
                            "power_curve": _shift_power(g.b3.to_numpy(), g, "h3")})
        r["gate_descriptive"] = float(np.mean(g.gate == "descriptive"))
        r["pre_reject"] = float(np.mean(g.p_pre < 0.05))
        r["K19_mean"] = float(g.K19.mean())
        r["K_soft_mean"] = float(g.K_soft.mean())
    elif part == "h2":
        for nm in ("prim", "all"):
            t = float(g[f"theta_rated_{nm}"].iloc[0])
            b = _bias(g[f"th_{nm}"], t)
            c = _cover(g[f"lo95_{nm}"], g[f"hi95_{nm}"], t)
            b.update({"truth_rated": t, "cover95": c, "cover95_ok": _in(c, CRITERIA["cover95"]),
                      "cover90": _cover(g[f"lo90_{nm}"], g[f"hi90_{nm}"], t),
                      "mean_se": float(g[f"se_{nm}"].mean()),
                      "reject": float(np.mean(g[f"p_{nm}"] < 0.05)),
                      "mde": est.mde(float(g[f"se_{nm}"].mean()), float(g[f"G_{nm}"].mean()) - 1),
                      "G": float(g[f"G_{nm}"].mean()), "N": float(g[f"N_{nm}"].mean())})
            r[nm] = b
        r["kappa_obs"] = float(g.kappa_obs.mean())
        r["theta_true"] = sc["theta_true"]
    elif part == "h4":
        # truth = the estimand beta4 + J_g (DESIGN.md 10.4; the first run used beta4 alone)
        J = h4_J(sc)
        b4 = sc["beta4"] + J
        r["J_g"] = J
        r["b4"] = _bias(g.b4, b4)
        c = _cover(g.lo95, g.hi95, b4)
        r["b4"].update({"cover95_ri": c, "cover95_ok": _in(c, CRITERIA["cover95"]),
                        "reject_ri": float(np.mean(g.p4 <= 0.05)),
                        "placebo_sd": float(g.plac_sd.mean())})
        if sc["beta4"] == 0:
            sz = r["b4"]["reject_ri"]
            # size at estimand 0: exact shift of the null replications (interval excludes J)
            sz = float(np.mean((g.lo95 > J) | (g.hi95 < J)))
            r["b4"].update({"size_ri": sz, "size_mcse": _mcse(sz, n),
                            "size_ok": _in(sz, CRITERIA["size"]),
                            "power_curve": _shift_power(g.b4.to_numpy(), g, "h4", J)})
    else:
        brk, dgp = sc["brk"], sc["dgp"]
        c = {br: _cover(g[f"{br}_lo95"], g[f"{br}_hi95"], brk) for br in ("ts", "rw")}
        truth_cls = _s5_truth(g, brk)
        agree = float(np.mean(g.matters == truth_cls))
        r.update({"cover95_ts": c["ts"], "cover95_rw": c["rw"],
                  "cover95_matching": c[dgp],
                  "cover95_ok": _in(c[dgp], CRITERIA["s5_cover95"]),
                  "pick_matching": float(np.mean(g.branch == dgp)),
                  "matters_share": float(np.mean(g.matters == "matters")),
                  "truth_classification": truth_cls, "agree": agree,
                  "agree_ok": agree >= CRITERIA["s5_agree"],
                  "bias_ts": _bias(g.ts_est, brk), "bias_rw": _bias(g.rw_est, brk)})
    return r


def _shift_power(b0: np.ndarray, g: pd.DataFrame, part: str, offset: float = 0.0) -> dict:
    """Power of the randomisation test at beta = m x Delta from the beta = 0 replications: the
    real estimate shifts by beta and the placebo distribution does not, so the rejection rate at
    beta is the share of null replications whose interval excludes -beta (ci of est + beta
    excludes 0 iff est's ci excludes -beta). offset: the null replications' estimand (H4: J_g),
    so the curve is in estimand units: at estimand beta, est + beta - offset is tested."""
    if part == "h3":
        lo, hi, delta = g.lo95_3.to_numpy(), g.hi95_3.to_numpy(), D1
    else:
        lo, hi = g.lo95.to_numpy(), g.hi95.to_numpy()
        delta = 0.05 if "emp" in g.scenario.iloc[0] else 0.03
    out = {}
    for m in (0.5, 1, 2, 3, 4, 6, 8, 12):
        b = m * delta - offset
        out[f"{m:g}D"] = float(np.mean((lo > -b) | (hi < -b)))
    return out


def _s5_truth(g: pd.DataFrame, brk: float) -> str:
    """Check 5 (accepted 2026-10-29): the classification under the planted truth, from the ES 3a(4) rule
    applied to both branches centred at the planted break with their median 95% half-widths."""
    from ailabor.analysis import p2_estimators as est
    hw = {br: float(np.median((g[f"{br}_hi95"] - g[f"{br}_lo95"]) / 2)) for br in ("ts", "rw")}
    return est.pretest_matters({"est": brk, "ci": (brk - hw["ts"], brk + hw["ts"])},
                               {"est": brk, "ci": (brk - hw["rw"], brk + hw["rw"])},
                               0.05)["classification"]


def summarize(out_dir: Path | None = None, report_dir: Path | None = None) -> dict:
    """Checks 1-5 against the criteria, from the replications in OUT; writes summary.json."""
    out_dir = out_dir or OUT
    report_dir = report_dir or REPORT
    files = sorted(out_dir.glob("mc_*.parquet"))
    if not files:
        raise SystemExit(f"no replications in {out_dir}")
    res = {}
    for f in files:
        g = pd.read_parquet(f)
        name = g.scenario.iloc[0]
        part = name.split("_")[0]
        res[name] = summarize_part(part, g)
    rec = {"criteria": CRITERIA, "scenarios": res,
           "note": "simulated layouts and outcomes only; see DESIGN.md"}
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(json.dumps(rec, indent=1, default=_js))
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guard")
    g.add_argument("rest", nargs=argparse.REMAINDER)
    t = sub.add_parser("time")
    t.add_argument("--reps", type=int, default=3)
    m = sub.add_parser("mc")
    m.add_argument("--part", required=True, choices=PARTS)
    m.add_argument("--scenario", required=True)
    m.add_argument("--reps", type=int)
    sub.add_parser("report")
    sub.add_parser("summarize")
    a = ap.parse_args(argv)
    rec = check_compute(CORE)
    log(f"compute check passed: {rec}")
    if a.cmd == "guard":
        cmd = [x for x in a.rest if x != "--"]
        os.setpgrp() if os.getpgrp() != os.getpid() else None
        p = subprocess.Popen(["taskset", "-c", str(CORE), *cmd], env=os.environ.copy())
        while p.poll() is None:
            if mem_available_gb() < MIN_MEM_GB:
                p.terminate()
                log(f"MemAvailable below {MIN_MEM_GB} GB; stopped {cmd}")
                raise SystemExit(3)
            time.sleep(5)
        raise SystemExit(p.returncode)
    pin(CORE)
    start_watchdog()
    if a.cmd == "time":
        r = time_parts(a.reps)
        REPORT.mkdir(parents=True, exist_ok=True)
        (REPORT / "timing.json").write_text(json.dumps(r, indent=1))
    elif a.cmd == "mc":
        mc(a.part, a.scenario, a.reps or REPS[a.part])
    elif a.cmd == "report":
        report()
    else:
        summarize()


if __name__ == "__main__":
    main()
