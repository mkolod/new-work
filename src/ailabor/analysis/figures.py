"""Paper 2 figures (preregistration section 14; docs/figure_style.md): the tidy files for the seven
preregistered displays. Presentation only; numbers of record come from the analysis.

`tidy(res, extra)` turns the result of `p2_analysis.run_all` (plus the per-unit counts and the
H2 item scores it used, `extra`) into one CSV per figure; papers/p2_new_work/analysis/figures/
make_figures.R draws them with R/figures/theme_ailabor.R. **Before the tag only
`simulated_results()` feeds it**: every block is produced by the real analysis functions on
simulated data (no real outcome), and each file carries `source = "SIMULATED"`.

Run: python -m ailabor.analysis.p2_figures simulated <data_dir> [<fig_dir>]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est

LEVELS = (0.5, 0.9, 0.95)
BLS_SOFTWARE_PACE = float(np.log(1995.7 / 1692.1) / 10)   # Machovec, Rieley and Rolen (2025)


def _z(lv: float) -> float:
    return float(stats.norm.ppf(0.5 + lv / 2))


def _intervals(e: float, se: float | None, ci90=None, ci95=None) -> dict:
    """lower_/upper_ for 0.5, 0.9, 0.95: normal from se where given (50% always needs it);
    the stored 90/95% intervals (randomisation, fixed-b, CR3 t) replace the normal ones."""
    out = {}
    for lv in LEVELS:
        lo = hi = np.nan
        if se is not None and np.isfinite(se):
            lo, hi = e - _z(lv) * se, e + _z(lv) * se
        if lv == 0.9 and ci90 is not None:
            lo, hi = ci90
        if lv == 0.95 and ci95 is not None:
            lo, hi = ci95
        out[f"lower_{lv:g}"], out[f"upper_{lv:g}"] = lo, hi
    return out


# --------------------------------------------------------------------------- figure 1

def fig1(w: pd.DataFrame, k09: pd.DataFrame | None, bins: int = 20) -> tuple[pd.DataFrame, ...]:
    """Binned new-title rate (20 bins of E) for 2009, 2019 and 2024 and each sample's Poisson
    fit of k on E with offset log n (HC1, one row per unit) with 50/90/95% bands on the rate."""
    import statsmodels.api as sm
    sets = {"2019": w[["k0", "n0", "E"]].set_axis(["k", "n", "E"], axis=1),
            "2024": w[["k1", "n1", "E"]].set_axis(["k", "n", "E"], axis=1)}
    if k09 is not None:
        sets["2009"] = k09[["k", "n", "E"]]
    edges = np.quantile(w.E, np.linspace(0, 1, bins + 1))
    grid = np.linspace(w.E.min(), w.E.max(), 60)
    pts, bands = [], []
    for y, d in sets.items():
        d = d[d.n > 0]
        b = np.clip(np.searchsorted(edges, d.E, side="right") - 1, 0, bins - 1)
        g = d.assign(bin=b).groupby("bin").agg(k=("k", "sum"), n=("n", "sum"), E=("E", "mean"))
        pts.append(g.assign(rate=1000 * g.k / g.n, year=y).reset_index())
        X = sm.add_constant(d.E.to_numpy())
        f = sm.GLM(d.k.to_numpy(), X, family=sm.families.Poisson(),
                   offset=np.log(d.n.to_numpy())).fit(cov_type="HC1")
        Xg = sm.add_constant(grid)
        eta = Xg @ f.params
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, f.cov_params(), Xg))
        for lv in LEVELS:
            bands.append(pd.DataFrame({"x": grid, "year": y, "level": lv,
                                       "lower": 1000 * np.exp(eta - _z(lv) * se),
                                       "upper": 1000 * np.exp(eta + _z(lv) * se),
                                       "fit": 1000 * np.exp(eta)}))
    return pd.concat(pts, ignore_index=True), pd.concat(bands, ignore_index=True)


# --------------------------------------------------------------------------- figure 2

def fig2(items: pd.DataFrame, theta: dict, delta: float, n_dots: int = 50) -> pd.DataFrame:
    """Within-occupation gap in rated exposure (mean of new minus mean of comparators) per
    occupation, as 50 quantiles for a quantile dotplot, by window; theta and its intervals."""
    rows = []
    for win, d in items.groupby("window"):
        m = d.groupby(["occ", "is_new"]).score.mean().unstack()
        gap = (m[1] - m[0]).dropna().to_numpy()
        q = np.quantile(gap, (np.arange(n_dots) + 0.5) / n_dots)
        rows.append(pd.DataFrame({"window": win, "q": q, "n_occ": len(gap)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["theta"] = theta
    return out.assign(theta=theta["est"], delta=delta, **{
        k: v for k, v in _intervals(theta["est"], theta["se"], theta.get("ci90"),
                                    theta.get("ci95")).items()})


# --------------------------------------------------------------------------- figure 3

def fig3(res: dict, c: dict) -> pd.DataFrame:
    """All H estimates in units of their margins (estimate / Delta, so the shaded margin is
    [-1, 1]): H1 and H2 confirmatory, H3 and H4a/H4b secondary; raw estimate and label kept."""
    m = c["margins"]
    rows = []
    h1 = res["h1"]["fepois"]
    rows.append(("H1", "confirmatory", h1["est"], h1["se"], h1.get("ci90"), h1.get("ci95"),
                 m["h1"], res.get("labels", {}).get("H1", "")))
    h2 = res["h2"]["primary"]
    rows.append(("H2", "confirmatory", h2["est"], h2["se"], h2.get("ci90"), h2.get("ci95"),
                 m["h2"], res.get("labels", {}).get("H2", "")))
    h3 = res["h3"]
    rows.append(("H3", "secondary", h3["fit"]["S"]["est"], None, h3["ci90"], h3["ci95"],
                 m["h3"], "descriptive"))
    sw = res["h4"]["main"]["software"]
    for h in ("H4a", "H4b"):
        rows.append((h, "secondary", sw[h]["est"], None, sw[h]["ci90"], sw[h]["ci95"],
                     m[h.lower()], res["h4"].get("labels", {}).get(h, "")))
    out = []
    for hyp, panel, e, se, c90, c95, d, lab in rows:
        iv = _intervals(e, se, c90, c95)
        out.append({"hyp": hyp, "panel": panel, "estimate_raw": e, "delta": d, "label": lab,
                    "estimate": e / d, **{k: v / d for k, v in iv.items()}})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- figure 4

def fig4(res: dict, years: float = 6.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Placebo distributions with the software value: H3 (placebo sets), H4a and H4b (placebo
    triples). H4a's panel also carries the BLS 2023-33 projection pace for software developers
    times the 2019-25 interval, a descriptive reference only (not a counterfactual)."""
    sw = res["h4"]["main"]["software"]
    d = [pd.DataFrame({"panel": "H3", "beta": res["h3"]["placebo"]})]
    marks = [{"panel": "H3", "kind": "software", "value": res["h3"]["fit"]["S"]["est"]}]
    for h in ("H4a", "H4b"):
        d.append(pd.DataFrame({"panel": h, "beta": sw[h]["placebo"]}))
        marks.append({"panel": h, "kind": "software", "value": sw[h]["est"]})
    marks.append({"panel": "H4a", "kind": "bls_projection_pace", "value": BLS_SOFTWARE_PACE * years})
    return pd.concat(d, ignore_index=True), pd.DataFrame(marks)


# --------------------------------------------------------------------------- figure 5

def s5_paths(y: pd.Series, fit=("2015Q1", "2019Q4"), bw_coef: float = 1.3) -> pd.DataFrame:
    """Presentation of S5's two counterfactual paths for quarters after the fit window: the
    trend-stationary extrapolation (OLS on trend and quarter effects over the fit window; bands
    from the parameter covariance plus the residual variance) and the random walk with drift
    (drift and quarter effects from the fit window's differences; variance h * omega^2 + h^2 *
    omega^2 / T, Newey-West omega^2). The deviation of record is s5_branches' mean deviation."""
    y = y.sort_index()
    idx = y.index
    fm = (idx >= pd.Period(fit[0], "Q")) & (idx <= pd.Period(fit[1], "Q"))
    t = np.array([(p - idx[0]).n for p in idx], float)
    q = np.array([p.quarter for p in idx])
    X = np.column_stack([np.ones(len(t)), t] + [(q == k).astype(float) for k in (2, 3, 4)])
    b, *_ = np.linalg.lstsq(X[fm], y[fm].to_numpy(), rcond=None)
    e = y[fm].to_numpy() - X[fm] @ b
    s2 = e @ e / (fm.sum() - X.shape[1])
    V = s2 * np.linalg.inv(X[fm].T @ X[fm])
    after = idx > pd.Period(fit[1], "Q")
    Xa = X[after]
    mu_ts = Xa @ b
    se_ts = np.sqrt(np.einsum("ij,jk,ik->i", Xa, V, Xa) + s2)
    yf = y[fm]
    dy = np.diff(yf.to_numpy())
    qd = np.array([p.quarter for p in yf.index[1:]])
    D = np.column_stack([(qd == k).astype(float) for k in (1, 2, 3, 4)])
    sq = np.linalg.lstsq(D, dy, rcond=None)[0]
    om2 = float(est._nw_lrv((dy - D @ sq)[:, None], bw_coef * np.sqrt(len(dy)))[0, 0])
    last = yf.index[-1]
    pa = idx[after]
    h = np.array([(p - last).n for p in pa], float)
    mu_rw = yf.iloc[-1] + np.array([sum(sq[(last + j).quarter - 1] for j in range(1, int(k) + 1))
                                    for k in h])
    se_rw = np.sqrt(om2 * h + h ** 2 * om2 / len(dy))
    rows = []
    for br, mu, se in (("trend-stationary", mu_ts, se_ts), ("random walk", mu_rw, se_rw)):
        for lv in LEVELS:
            rows.append(pd.DataFrame({"quarter": pa.astype(str), "branch": br, "level": lv,
                                      "fit": mu, "lower": mu - _z(lv) * se,
                                      "upper": mu + _z(lv) * se}))
    return pd.concat(rows, ignore_index=True)


def fig5(series: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed quarterly log employment (5415, the comparison, and the publishers and 518 as
    separate pre/post segments, never joined) and the two extrapolation paths for 5415 and the
    comparison."""
    obs, paths = [], []
    for kind in ("series", "comparison"):
        for name, f in series[kind].items():
            obs.append(pd.DataFrame({"quarter": f.index.astype(str), "series": name,
                                     "segment": "all", "log_emp": f.log_emp.to_numpy()}))
            paths.append(s5_paths(f.log_emp).assign(series=name))
    for name, sg in series["segments"].items():
        for part in ("pre", "post"):
            f = sg[part]
            obs.append(pd.DataFrame({"quarter": f.index.astype(str), "series": name,
                                     "segment": part, "log_emp": f.log_emp.to_numpy()}))
    return pd.concat(obs, ignore_index=True), pd.concat(paths, ignore_index=True)


# --------------------------------------------------------------------------- figure 6

def fig6(s7: dict) -> pd.DataFrame:
    """S7 composition: share of each category in 2019 and 2024 (SDR 95% interval) for the
    software group and the top exposure tercile, and the employment totals."""
    rows = []
    for grp in ("software", "top_tercile"):
        r = s7[grp]
        for v in A.S7_VARS:
            for cat, x in r[v].items():
                for y in ("2019", "2024"):
                    s = x[y]
                    rows.append({"group": grp, "variable": v, "category": cat, "year": y,
                                 "estimate": s["share"],
                                 **_intervals(s["share"], s["se"])})
        for y in ("2019", "2024"):
            e = r[f"employment_{y}"]
            rows.append({"group": grp, "variable": "employment", "category": "employed",
                         "year": y, "estimate": e["total"], **_intervals(e["total"], e["se"])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figure 7

def fig7(measures: list[dict], c: dict) -> pd.DataFrame:
    """H1 and H2 under every exposure measure of section 5 (rows: hyp, measure, est, se, ci90,
    ci95), in units of the margin."""
    out = []
    for r in measures:
        d = c["margins"][r["hyp"].lower()]
        iv = _intervals(r["est"], r.get("se"), r.get("ci90"), r.get("ci95"))
        out.append({"hyp": r["hyp"], "measure": r["measure"], "primary": r.get("primary", False),
                    "estimate": r["est"] / d, **{k: v / d for k, v in iv.items()}})
    return pd.DataFrame(out)


def measure_rows(res: dict) -> list[dict]:
    """Figure 7 rows from a run's result: H1 under the primary measure and robustness 12's
    measures, and H2's primary theta (the rater is H2's only measure)."""
    h1 = res["h1"]["fepois"]
    rows = [{"hyp": "H1", "measure": "eloundou_human_beta (primary)", "primary": True,
             **{k: h1[k] for k in ("est", "se", "ci90", "ci95")}}]
    for m, r in res["r12_measures"].items():
        rows.append({"hyp": "H1", "measure": m, "primary": False,
                     **{k: r[k] for k in ("est", "se", "ci90", "ci95")}})
    h2 = res["h2"]["primary"]
    rows.append({"hyp": "H2", "measure": "rater (primary)", "primary": True,
                 **{k: h2[k] for k in ("est", "se", "ci90", "ci95")}})
    return rows


# --------------------------------------------------------------------------- all

def tidy(res: dict, extra: dict, c: dict) -> dict[str, pd.DataFrame]:
    pts, bands = fig1(extra["w"], extra.get("k09"))
    dist, marks = fig4(res)
    obs, paths = fig5(extra["s5_series"])
    out = {"fig1_points": pts, "fig1_bands": bands,
           "fig2_gaps": fig2(extra["h2_items"], res["h2"]["primary"], c["margins"]["h2"]),
           "fig3_estimates": fig3(res, c), "fig4_placebo": dist, "fig4_marks": marks,
           "fig5_observed": obs, "fig5_paths": paths, "fig6_composition": fig6(res["s7"]),
           "fig7_measures": fig7(res.get("measures") or measure_rows(res), c)}
    src = extra.get("source", "REAL")
    return {k: v.assign(source=src) for k, v in out.items()}


def write(tables: dict[str, pd.DataFrame], data_dir: Path) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for k, v in tables.items():
        p = data_dir / f"{k}.csv"
        v.to_csv(p, index=False)
        out.append(p)
    return out


# --------------------------------------------------------------------------- simulated inputs

def simulated_results(seed: int = 20261107, perms: int = 99, sets: int = 200) -> tuple[dict,
                                                                                        dict]:
    """A result dict of run_all's shape, every block from the real analysis functions on
    SIMULATED data (no file is read except the config): H1/H3 on a stand-in layout of 300 units,
    H2 on simulated items, H4 on a synthetic panel, S5 on synthetic QCEW quarters, S7 on
    synthetic persons, and the exposure-measure rows from H1 under noisy copies of E."""
    from ailabor.analysis import p2_sim as sim
    c = A.cfg()
    c = {**c, "inference": {**c["inference"], "h1_permutations": perms, "h3_random_sets": sets,
                            "h4_random_sets": sets, "h4_min_employment": 5e4}}
    rng = np.random.default_rng(seed)
    n = 300
    E = rng.normal(size=n)
    n0, n1 = rng.integers(3, 60, n), rng.integers(3, 60, n)
    a = rng.normal(-2.5, 0.6, n)
    k0 = np.minimum(sim.nb_counts(n0 * np.exp(a), 3.0, rng), n0)
    k1 = np.minimum(sim.nb_counts(n1 * np.exp(a + 0.1 * E), 3.0, rng), n1)
    occ = [f"{i:04d}" for i in range(n)]
    S = np.zeros(n)
    S[:3] = 1
    major = np.where(np.arange(n) < 40, "15", rng.choice(["11", "13", "29", "41", "43"], n))
    w = pd.DataFrame({"k0": k0, "n0": n0, "k1": k1, "n1": n1, "E": E, "S": S, "DS": 0.0,
                      "RS": 0.0, "major": major, "emp21": rng.uniform(1e4, 5e5, n)},
                     index=pd.Index(occ, name="code"))
    w.loc[w.index[3], "DS"] = 1.0
    w.loc[w.index[4], "RS"] = 1.0
    res: dict = {"label": "SIMULATED"}
    res["h1"] = A.analyse_h1(w, rng, c)
    res["h3"] = A.analyse_h3(w, rng, c)
    k09 = pd.DataFrame({"k": np.minimum(sim.nb_counts(n0 * np.exp(a), 3.0, rng), n0), "n": n0,
                        "E": E})
    # H2: 120 occupations, 2 comparators per new task, scores on the beta scale
    rows, tid = [], 0
    for o in range(120):
        base = rng.uniform(0.1, 0.7)
        for _ in range(rng.integers(1, 4)):
            tid += 1
            sc = lambda m: float(rng.choice([0.0, 0.5, 1.0], p=_p3(m)))
            rows.append({"occ": f"o{o}", "task_id": tid, "pair_id": tid, "is_new": 1,
                         "ai_flag": bool(rng.random() < 0.05), "score": sc(base - 0.05),
                         "window": "post"})
            for _ in range(2):
                rows.append({"occ": f"o{o}", "task_id": -tid, "pair_id": tid, "is_new": 0,
                             "ai_flag": False, "score": sc(base), "window": "post"})
    items = pd.DataFrame(rows)
    items["item"] = [f"i{i:06d}" for i in range(len(items))]
    res["h2"] = A.analyse_h2(items.drop(columns="score"), items[["item", "score"]], c)
    res["holm"] = est.holm([res["h1"]["permutation"]["p"], res["h2"]["primary"]["p"]]).tolist()
    res["labels"] = {
        "H1": est.label(res["holm"][0], res["h1"]["fepois"]["ci90"], c["margins"]["h1"]),
        "H2": est.label(res["holm"][1], res["h2"]["primary"]["ci90"], c["margins"]["h2"])}
    # H4 on a synthetic panel
    m = 150
    units = pd.DataFrame({"E": rng.normal(size=m), "emp21": rng.uniform(6e4, 4e5, m)},
                         index=pd.Index(range(m), name="occ"))
    lay = {"units": units, "years": (2013, 2019, 2025),
           "groups": {"software": [0, 1], "data_scientists": [2], "research_scientists": [3]}}
    pan = units.copy()
    e, wg = units.emp21.to_numpy() * np.exp(rng.normal(0, .3, m)), 6e4 * np.exp(rng.normal(0, .4, m))
    for y in ("13", "19", "25"):
        pan[f"emp{y}"], pan[f"wage{y}"] = e, wg
        e, wg = e * np.exp(rng.normal(0, .2, m)), wg * np.exp(rng.normal(0, .1, m))
    pan.attrs.update({"dropped_emp_missing": [], "wage_missing": []})
    main = A.analyse_h4(pan, lay, rng, c, {"13": 1.0, "19": 1.0, "25": 1.0}, keep_placebo=True,
                        groups=("software",))
    ps = [main["software"][h]["p"] for h in ("H4a", "H4b")]
    q = est.bh(ps).tolist()
    res["h4"] = {"main": main, "labels": {h: est.label(q[i], main["software"][h]["ci90"],
                                                       c["margins"][h.lower()], secondary=True)
                                          for i, h in enumerate(("H4a", "H4b"))}}
    # S5
    qc = _sim_qcew(rng)
    cpi = pd.Series(np.linspace(210, 335, 72), index=pd.period_range("2009Q1", periods=72,
                                                                      freq="Q"))
    s5s = A.s5_series(qc, cpi, c)
    res["s5"] = A.analyse_s5(s5s, c, fixedb_reps=2000)
    # S7
    fr, wt = {}, {}
    Eu = pd.Series(rng.normal(size=8), index=["1010", "1021", "1022", "2000", "3000", "4000",
                                              "5000", "6000"])
    for y in (2019, 2024):
        p = _sim_pums(rng, Eu.index.tolist())
        fr[y] = A.s7_frame(p.assign(OCCP=p.OCCP), Eu, 2009, c)   # 2009: codes used as given
        wt[y] = (p.PWGTP.to_numpy(float), p[[f"PWGTP{i}" for i in range(1, 81)]].to_numpy(float))
    res["s7"] = A.analyse_s7(fr, wt)
    # exposure measures: H1 under noisy copies of E (stand-ins for section 5's measures)
    meas = []
    for name, noise in (("Eloundou human beta (primary)", 0.0), ("Eloundou GPT-4 beta", 0.3),
                        ("AIOE", 0.5), ("SML", 0.9), ("Webb AI", 1.2)):
        wm = w.assign(Em=est.standardise(w.E + noise * rng.normal(size=n)))
        r = est.ppml_twosample(wm, ["Em"])["Em"]
        meas.append({"hyp": "H1", "measure": name, "primary": noise == 0.0, "est": r["est"],
                     "se": r["se"], "ci90": r["ci90"], "ci95": r["ci95"]})
    meas.append({"hyp": "H2", "measure": "rater (primary)", "primary": True,
                 **{k: res["h2"]["primary"][k] for k in ("est", "se", "ci90", "ci95")}})
    res["measures"] = meas
    extra = {"w": w, "k09": k09, "h2_items": items, "s5_series": s5s, "source": "SIMULATED"}
    return res, extra


def _p3(m: float) -> list[float]:
    m = float(np.clip(m, 0.05, 0.95))
    p1 = m * 0.6
    p2 = (m - p1) * 2
    p2 = min(p2, 1 - p1)
    return [1 - p1 - p2, p2, p1]


def _sim_qcew(rng: np.random.Generator) -> pd.DataFrame:
    idx = pd.period_range("2010Q1", "2026Q1", freq="Q")
    rows = []
    for code, base in (("54", 9e6), ("5415", 2.2e6), ("5112", 4e5), ("513210", 5e5),
                       ("518", 3e5)):
        lvl = np.log(base)
        for i, q in enumerate(idx):
            lvl += 0.007 + rng.normal(0, 0.006)
            if (code == "5112" and q >= pd.Period("2022Q1", "Q")) or (
                    code == "513210" and q < pd.Period("2022Q1", "Q")):
                continue
            emp = np.exp(lvl + 0.01 * (q.quarter == 4))
            wage = 1500 * np.exp(0.008 * i + rng.normal(0, 0.01))
            rows.append({"quarter": q, "own": "5", "industry": code, "emp": emp, "wage": wage,
                         "wages": wage * emp * 13, "disclosed": True})
    return pd.DataFrame(rows)


def _sim_pums(rng: np.random.Generator, codes: list[str], n: int = 4000) -> pd.DataFrame:
    d = pd.DataFrame({"OCCP": rng.choice(codes, n), "AGEP": rng.integers(18, 70, n),
                      "SCHL": rng.integers(14, 25, n), "SEX": rng.integers(1, 3, n),
                      "RAC1P": rng.choice([1, 1, 1, 2, 6, 8], n), "HISP": rng.choice([1] * 5 + [2], n),
                      "DIVISION": rng.integers(1, 10, n), "PWGTP": rng.integers(5, 60, n)})
    for i in range(1, 81):
        d[f"PWGTP{i}"] = np.maximum(1, d.PWGTP + rng.integers(-6, 7, n))
    return d


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] != "simulated":
        raise SystemExit("usage: python -m ailabor.analysis.p2_figures simulated <data_dir> "
                         "[<fig_dir>]   (real figures are drawn after the run)")
    data = Path(argv[1])
    res, extra = simulated_results()
    write(tidy(res, extra, A.cfg()), data)
    if len(argv) > 2:
        from ailabor.utils.figures import draw
        draw("papers/p2_new_work/analysis/figures/make_figures.R", data, argv[2])


if __name__ == "__main__":
    main()
