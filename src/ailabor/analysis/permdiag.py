"""Paper 2, H1: diagnosis of the permutation test's over-rejection on the real layout and a
simulation of candidate p-values (SIMULATED outcomes on the real layout; no real outcome read).

DIAGNOSIS ONLY. The p-value of record (D-2.8, preregistration section 7) is not changed here; the
author decides. Report: papers/p2_new_work/analysis/dryrun/PERMUTATION_DIAGNOSIS.md.

Model (as `p2_estimators.ppml_twosample`): the binomial-logit form of two-sample PPML,
logit p_o = log(n_o,24 / n_o,19) + tau + beta E_o, units with K_o = k_o,19 + k_o,24 = 0 dropped.
One row per occupation, so "cluster by occupation" = heteroskedasticity-robust (HC).

Candidate tests of H0: beta = beta0 (two-sided, 5%). Coverage of each is computed by testing at
the true beta (the inverted interval covers it iff the test does not reject), power by testing
beta0 = 0.
  perm      the record: |b| against |b*| with E permuted over all units (999 draws); for the
            replayed scenarios these are the dry run's own permutations (same stream)
  perm_t    the same permutations, studentised: |t| = |b - beta0| / se_CR1 against |t*|
  sperm10   E permuted within deciles of n_19 + n_24 (write-in strata), unstudentised
  sperm10_t the same, studentised
  sperm5(_t) quintiles
  cr1       CR1 Wald, normal (shown beside the record now)
  cr2_bm    HC2/CR2 Wald with Bell-McCaffrey (Satterthwaite) df under the working model
  cr3       HC3/CR3 Wald, t with G - 1 df
  score     robust score (LM) test at beta0 (restricted fit), normal reference
  wild      restricted wild score bootstrap (Kline-Santos 2012), Webb six-point weights, 999
            draws, studentised score statistic

Run (tmux, taskset): python -m ailabor.analysis.p2_permdiag layout | time | mc --scenario ... |
summarize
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
from scipy import special, stats

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim

D1 = float(np.log(1.25))
PERMS = 999
BOOT = 999
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
TESTS = ["perm", "perm_t", "sperm10", "sperm10_t", "sperm5", "sperm5_t", "cr1", "cr2_bm", "cr3",
         "score", "wild"]
# MDE of record per cell (preregistration section 12, real-layout dry run, CR1 at beta1 = 0)
MDE = {("large", 1.0): 0.097, ("large", 3.0): 0.164, ("small", 1.0): 0.194,
       ("small", 3.0): 0.332}


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def out_dir() -> Path:
    from ailabor.utils import io
    return io.paths()["interim"] / "p2" / "permdiag"


def report_dir() -> Path:
    return _root() / "papers" / "p2_new_work" / "analysis" / "dryrun" / "permdiag"


def log(msg: str) -> None:
    (_root() / "logs").mkdir(exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(_root() / "logs" / "p2_permdiag.log", "a") as f:
        f.write(line + "\n")


def mem_check(min_gb: float = 40.0) -> None:
    with open("/proc/meminfo") as f:
        kb = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable"))
    if kb / 2 ** 20 < min_gb:
        raise SystemExit(f"MemAvailable {kb / 2 ** 20:.1f} GB < {min_gb} GB: stopped")


# =========================================================================== scenarios

def scenarios() -> list[dict]:
    """Per cell (size x phi): the five beta1 = 0 cells of the dry run (beta3 0, +-D, +-1),
    beta1 = +-D (replayed from the dry run's streams), beta1 = +-MDE (new streams)."""
    from ailabor.analysis import p2_dryrun as D
    out = []
    for size in ("large", "small"):
        for phi in (1.0, 3.0):
            pre = f"h1_{size}_phi{phi:g}_"
            for nm in ("b1+0D", "b3+D", "b3-D", "b3+1", "b3-1", "b1+1D", "b1-1D"):
                s = D.scenario("h1", pre + nm)
                out.append({**s, "replay": True, "reps": 2000 if nm in ("b1+0D", "b3+1", "b3-1")
                            else 1000})
            for sgn in (1, -1):
                m = MDE[(size, phi)]
                out.append({"size": size, "phi": phi, "beta1": sgn * m, "beta3": 0.0,
                            "name": f"{pre}b1{'+' if sgn > 0 else '-'}MDE", "replay": False,
                            "seed": [20261105, 2, int(size == "large"), int(phi), sgn + 1],
                            "reps": 1000})
    return out


def scenario(name: str) -> dict:
    return next(s for s in scenarios() if s["name"] == name)


# =========================================================================== estimators

def fit_batch(K, k1, off, X):
    """Batched binomial-logit fits with one regressor (X: (B, G)); returns b (B,), CR1 se (B,)
    with binom_fit's small-sample factor, fitted p (B, G)."""
    X = np.atleast_2d(X)
    B, G = X.shape
    co = est.binom_fit_batch(K, k1, off, X[..., None])
    eta = off + co[:, :1] + co[:, 1:2] * X
    p = special.expit(eta)
    w = K * p * (1 - p)
    h00, h01, h11 = w.sum(1), (w * X).sum(1), (w * X * X).sum(1)
    det = h00 * h11 - h01 ** 2
    r = k1 - K * p
    s0, s1 = r, r * X
    m00, m01, m11 = (s0 * s0).sum(1), (s0 * s1).sum(1), (s1 * s1).sum(1)
    # (Hi M Hi)_{11}, Hi = [[h11, -h01], [-h01, h00]] / det
    a0, a1 = -h01 / det, h00 / det
    v = a0 * a0 * m00 + 2 * a0 * a1 * m01 + a1 * a1 * m11
    adj = G / (G - 1) * (2 * G - 1) / (2 * G - 3)
    return co[:, 1], np.sqrt(adj * v), p


def hc_tests(K, k1, off, E, b0: float) -> dict:
    """CR1, CR2 (Bell-McCaffrey df) and CR3 Wald p-values for H0: beta = b0 from one fit."""
    b, _, p = fit_batch(K, k1, off, E[None])
    b, p = b[0], p[0]
    w = K * p * (1 - p)
    Xt = np.column_stack([np.sqrt(w), np.sqrt(w) * E])
    XtXi = np.linalg.inv(Xt.T @ Xt)
    h = np.einsum("ij,jk,ik->i", Xt, XtXi, Xt)
    g = (XtXi @ Xt.T)[1]                         # coefficient weights on working residuals
    e = (k1 - K * p) / np.sqrt(w)
    G = len(K)
    v1 = G / (G - 1) * (2 * G - 1) / (2 * G - 3) * np.sum(g ** 2 * e ** 2)
    v2 = np.sum(g ** 2 * e ** 2 / (1 - h))
    v3 = np.sum(g ** 2 * e ** 2 / (1 - h) ** 2)
    M = np.eye(G) - Xt @ XtXi @ Xt.T
    d = np.sqrt(g ** 2 / (1 - h))
    Bm = d[:, None] * M * d[None, :]
    df = np.trace(Bm) ** 2 / np.sum(Bm * Bm)
    t1, t2, t3 = [(b - b0) / np.sqrt(v) for v in (v1, v2, v3)]
    return {"b": float(b), "se1": float(np.sqrt(v1)), "se2": float(np.sqrt(v2)),
            "se3": float(np.sqrt(v3)), "df_bm": float(df), "maxh": float(h.max()),
            "cr1": float(2 * stats.norm.sf(abs(t1))), "cr2_bm": float(2 * stats.t.sf(abs(t2), df)),
            "cr3": float(2 * stats.t.sf(abs(t3), G - 1))}


def score_tests(K, k1, off, E, b0: float, rng, boot: int = BOOT) -> dict:
    """Robust score (LM) test and the restricted wild score bootstrap (Kline-Santos), Webb
    weights, for H0: beta = b0. Restricted model: tau only, offset off + b0 E."""
    o = off + b0 * E
    tau = 0.0
    for _ in range(100):                          # 1-d Newton for tau
        p = special.expit(o + tau)
        st = np.sum(k1 - K * p) / np.sum(K * p * (1 - p))
        tau += st
        if abs(st) < 1e-12:
            break
    p = special.expit(o + tau)
    w = K * p * (1 - p)
    u = k1 - K * p
    psi = (E - np.sum(w * E) / np.sum(w)) * u      # efficient score contributions
    T = psi.sum() / np.sqrt(np.sum(psi ** 2))
    V = rng.choice(WEBB, size=(boot, len(K)))
    Ts = (V @ psi) / np.sqrt((V ** 2) @ psi ** 2)
    return {"score": float(2 * stats.norm.sf(abs(T))),
            "wild": float((1 + np.sum(np.abs(Ts) >= abs(T))) / (1 + boot))}


def perm_tests(K, k1, off, E_keep, perms_keep, b0: float, se_obs: float, b_obs: float) -> tuple:
    """Unstudentised and studentised permutation p-values for H0: beta = b0 (offset off + b0 E,
    the permuted E as regressor). perms_keep: (R, G) permuted E on the kept units."""
    o = off + b0 * E_keep
    if b0 != 0.0:
        bb, ss, _ = fit_batch(K, k1, o, E_keep[None])
        b_obs, se_obs = bb[0], ss[0]
    else:
        b_obs = b_obs - 0.0
    bs, ses, _ = fit_batch(K, k1, o, perms_keep)
    R = len(bs)
    p_u = (1 + np.sum(np.abs(bs) >= abs(b_obs))) / (1 + R)
    p_t = (1 + np.sum(np.abs(bs / ses) >= abs(b_obs / se_obs))) / (1 + R)
    return float(p_u), float(p_t), float(np.std(bs))


def strata_of(n_tot: np.ndarray, q: int) -> np.ndarray:
    """Write-in strata: q groups of n_19 + n_24 by rank (design quantity, no outcome)."""
    r = stats.rankdata(n_tot, method="ordinal")
    return np.minimum((r - 1) * q // len(n_tot), q - 1)


def strat_perms(e: np.ndarray, strata: np.ndarray, R: int, rng) -> np.ndarray:
    out = np.empty((R, len(e)))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        vals = e[idx]
        out[:, idx] = np.stack([rng.permutation(vals) for _ in range(R)])
    return out


# =========================================================================== replication

def rep(lay, sc: dict, rng, crng, strata: dict, alloc) -> dict:
    """One replication. rng: the dry run's stream (outcome draw, then the 999 permutations of the
    record, then 50 allocation draws, consumed exactly as p2_realdry.real_rep does so that
    replayed scenarios reproduce the dry run); crng: the candidates' own stream."""
    out = sim.h1_outcome(lay, sc["beta1"], sc["beta3"], sc["phi"], rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    e_all = w.E.to_numpy(float)
    rec_perms = np.stack([rng.permutation(e_all) for _ in range(PERMS)])   # the record's draws
    for _ in range(50):
        alloc.draw(out["c09"], rng)
    K = (w.k0 + w.k1).to_numpy(float)
    keep = (K > 0) & (w.n0.to_numpy() > 0) & (w.n1.to_numpy() > 0)
    d = w[keep]
    Kk, k1 = K[keep], d.k1.to_numpy(float)
    off = np.log(d.n1.to_numpy(float) / d.n0.to_numpy(float))
    E = d.E.to_numpy(float)
    res = {"n_keep": int(keep.sum())}
    sperm = {q: strat_perms(e_all, strata[q], PERMS, crng)[:, keep] for q in (10, 5)}
    for tag, b0 in (("0", 0.0), ("tr", sc["beta1"])):
        if tag == "tr" and sc["beta1"] == 0.0:
            res.update({k.replace("_0", "_tr"): v for k, v in res.items() if k.endswith("_0")})
            break
        hc = hc_tests(Kk, k1, off, E, b0)
        if tag == "0":
            res.update({"b1": hc["b"], "se1": hc["se1"], "se2": hc["se2"], "se3": hc["se3"],
                        "df_bm": hc["df_bm"], "maxh": hc["maxh"]})
        for k in ("cr1", "cr2_bm", "cr3"):
            res[f"{k}_{tag}"] = hc[k]
        b_obs = hc["b"] - b0
        pu, pt, sdp = perm_tests(Kk, k1, off, E, rec_perms[:, keep], b0, hc["se1"], b_obs)
        res[f"perm_{tag}"], res[f"perm_t_{tag}"] = pu, pt
        if tag == "0":
            res["perm_sd"] = sdp
        for q in (10, 5):
            pu, pt, sdq = perm_tests(Kk, k1, off, E, sperm[q], b0, hc["se1"], b_obs)
            res[f"sperm{q}_{tag}"], res[f"sperm{q}_t_{tag}"] = pu, pt
            if tag == "0":
                res[f"sperm{q}_sd"] = sdq
        sc_ = score_tests(Kk, k1, off, E, b0, crng)
        res[f"score_{tag}"], res[f"wild_{tag}"] = sc_["score"], sc_["wild"]
    return res


def layout_and_strata(size: str):
    from ailabor.analysis import p2_realdry as R
    lay = R.real_h1_layout(size)
    n_tot = lay.n[2019] + lay.n[2024]
    strata = {q: strata_of(n_tot, q) for q in (10, 5)}
    alloc = est.Allocator(lay.xwalk, lay.occ.occ)
    return lay, strata, alloc


def mc(name: str, reps: int | None = None) -> Path:
    sc = scenario(name)
    reps = reps or sc["reps"]
    lay, strata, alloc = layout_and_strata(sc["size"])
    if sc["replay"]:
        rng = np.random.default_rng([*sc["seed"], 7])       # p2_realdry.mc_real's stream
    else:
        rng = np.random.default_rng(sc["seed"])
    crng = np.random.default_rng([*sc["seed"], 11])
    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    path = od / f"pd_{name}.parquet"
    rows, t0 = [], time.time()
    for i in range(reps):
        mem_check()
        rows.append({"scenario": name, "rep": i, "b1_true": sc["beta1"], "b3_true": sc["beta3"],
                     **rep(lay, sc, rng, crng, strata, alloc)})
        if (i + 1) % 50 == 0 or i + 1 == reps:
            pd.DataFrame(rows).to_parquet(path)
            log(f"{name}: {i + 1}/{reps} {time.time() - t0:.0f}s")
    return path


def claim(name: str) -> bool:
    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(od / f"{name}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


# =========================================================================== layout diagnosis

def layout_diagnosis() -> dict:
    """Design quantities only (write-in counts, exposure, simulated base rates): the
    information-weighted against the unweighted variance of E, and the permutation test's size
    this predicts, on the real layout and on the stand-in layout of the first dry run."""
    from ailabor.analysis import p2_realdry as R
    out = {}
    for lab, mk in (("real", R.real_h1_layout), ("standin", lambda s: sim.h1_layout(2, s))):
        for size in ("large", "small"):
            lay = mk(size)
            E = lay.occ.E.to_numpy()
            n19, n24 = lay.n[2019], lay.n[2024]
            mu = (n19 + n24) * lay.base_rate * np.exp(lay.occ.a.to_numpy())
            pr = n24 / (n19 + n24)
            w = mu * pr * (1 - pr)
            ew = np.average(E, weights=w)
            vw = np.average((E - ew) ** 2, weights=w)
            vu = np.var(E)
            ratio = np.sqrt(vu / vw)
            q = strata_of(n19 + n24, 5)
            # within-stratum permutation: expected variance of permuted E under the weights
            vs = sum(w[q == s].sum() * np.var(E[q == s]) for s in range(5)) / w.sum()
            out[f"{lab}_{size}"] = {
                "units": len(E), "spearman_E_n": float(stats.spearmanr(E, n19 + n24)[0]),
                "corr_E_a": float(np.corrcoef(E, lay.occ.a)[0, 1]),
                "var_E_unweighted": float(vu), "var_E_info_weighted": float(vw),
                "sd_ratio_perm_over_true": float(ratio),
                "predicted_perm_size": float(2 * stats.norm.sf(1.959964 / ratio)),
                "sd_ratio_strat5": float(np.sqrt(vs / vw)),
                "predicted_strat5_size": float(2 * stats.norm.sf(1.959964 / np.sqrt(vs / vw))),
                "mean_E_by_n_quintile": [float(E[q == s].mean()) for s in range(5)],
                "sd_E_by_n_quintile": [float(E[q == s].std()) for s in range(5)],
                "info_share_by_n_quintile": [float(w[q == s].sum() / w.sum()) for s in range(5)],
                "expected_share_K0": float(np.mean(np.exp(-mu)))}
    report_dir().mkdir(parents=True, exist_ok=True)
    (report_dir() / "layout_diagnosis.json").write_text(json.dumps(out, indent=1))
    return out


# =========================================================================== summary

def _mcse(p: float, n: int) -> float:
    return float(np.sqrt(p * (1 - p) / n))


def summarize() -> dict:
    """Size, coverage and power per scenario and test; replay check against the dry run."""
    from ailabor.analysis import p2_realdry as R
    res = {}
    real_dir, _ = R._real_paths()
    for sc in scenarios():
        p = out_dir() / f"pd_{sc['name']}.parquet"
        if not p.exists():
            continue
        g = pd.read_parquet(p)
        n = len(g)
        r = {"reps": n, "beta1": sc["beta1"], "beta3": sc["beta3"],
             "mean_b1": float(g.b1.mean()), "sd_b1": float(g.b1.std()),
             "mean_se1": float(g.se1.mean()), "mean_se2": float(g.se2.mean()),
             "mean_se3": float(g.se3.mean()), "median_df_bm": float(g.df_bm.median()),
             "median_perm_sd": float(g.perm_sd.median()),
             "median_sperm10_sd": float(g.sperm10_sd.median()),
             "median_sperm5_sd": float(g.sperm5_sd.median()), "tests": {}}
        for t in TESTS:
            rej0 = float(np.mean(g[f"{t}_0"] <= 0.05))
            cov = float(np.mean(g[f"{t}_tr"] > 0.05))
            r["tests"][t] = {"reject_at_0": rej0, "mcse": _mcse(rej0, n), "coverage95": cov,
                             "coverage_mcse": _mcse(cov, n)}
        if sc["replay"]:
            f = real_dir / f"mc_{sc['name']}.parquet"
            if f.exists():
                h = pd.read_parquet(f).iloc[:n]
                r["replay"] = {"max_abs_diff_b1": float(np.max(np.abs(h.b1.to_numpy()
                                                                      - g.b1.to_numpy()))),
                               "perm_p_equal": bool(np.allclose(h.p1_perm.to_numpy(),
                                                                g.perm_0.to_numpy()))}
        res[sc["name"]] = r
    report_dir().mkdir(parents=True, exist_ok=True)
    (report_dir() / "summary.json").write_text(json.dumps(res, indent=1))
    return res


def time_reps(reps: int = 3) -> dict:
    out = {}
    for nm in ("h1_large_phi3_b1+0D", "h1_large_phi3_b1+1D"):
        sc = scenario(nm)
        lay, strata, alloc = layout_and_strata(sc["size"])
        rng, crng = np.random.default_rng(1), np.random.default_rng(2)
        t0 = time.perf_counter()
        for _ in range(reps):
            rep(lay, sc, rng, crng, strata, alloc)
        out[nm] = (time.perf_counter() - t0) / reps
    tot = sum(s["reps"] * (out["h1_large_phi3_b1+0D"] if s["beta1"] == 0 else
                           out["h1_large_phi3_b1+1D"]) for s in scenarios())
    out["core_hours"] = tot / 3600
    out["wall_hours_6_cores"] = tot / 3600 / 6
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["layout", "time", "mc", "summarize", "list"])
    ap.add_argument("--scenario", nargs="*")
    ap.add_argument("--reps", type=int)
    a = ap.parse_args(argv)
    if a.what == "layout":
        print(json.dumps(layout_diagnosis(), indent=1))
    elif a.what == "time":
        print(json.dumps(time_reps(a.reps or 3), indent=1))
    elif a.what == "list":
        print(" ".join(s["name"] for s in sorted(scenarios(), key=lambda s: -s["reps"])))
    elif a.what == "mc":
        for nm in a.scenario:
            if claim(nm):
                mc(nm, a.reps)
    else:
        print(json.dumps(summarize(), indent=1)[:5000])


if __name__ == "__main__":
    main()
