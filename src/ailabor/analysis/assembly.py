"""Paper 2: the secondary analyses, robustness items, placebo treatments and section 11 magnitudes
that `p2_analysis.run_all` runs after H1-H4, S5 and S7 (author decision 2026-11-07, D: wired
before the tag). Each function takes frames that the run builds from the real inputs (after the
prereg-p2-v1 tag) and that the tests build from simulated data; none reads a file itself, except
`s3_items`, `r6_items` and `noninc_items`, which build rater items in the guarded items stage.

Sections: S1 (10.1), S2 (10.2), S3 (10.3), S4 (4.5), H1 heterogeneity (10.8), robustness 6, 7,
8, 9 (H3), 12 (9), the placebo treatments (8), the non-incumbent statements (4.2), section 11.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_secondary as sec

REASONS = ("cost", "institutions", "preferences", "presence")


# --------------------------------------------------------------------------- S1 (10.1)

def onet_exposure(occ_level: pd.DataFrame, wts: pd.Series) -> pd.Series:
    """Eloundou human beta on O*NET-SOC codes (S1's unit), standardised with OEWS May 2021
    employment of the 6-digit SOC split equally among its O*NET-SOC codes (implementation choice,
    2026-11-07). Index O*NET-SOC code."""
    d = occ_level[["O*NET-SOC Code", "human_rating_beta"]].dropna().rename(
        columns={"O*NET-SOC Code": "occ", "human_rating_beta": "raw"})
    d["soc"] = d.occ.str[:7]
    d["w"] = d.soc.map(wts) / d.groupby("soc").occ.transform("size")
    d = d[d.w > 0]
    return pd.Series(est.standardise(d.raw.to_numpy(), d.w.to_numpy()), index=d.occ.to_numpy(),
                     name="E")


def s1_updates(ups: pd.DataFrame, E: pd.Series) -> pd.DataFrame:
    """One row per update event (occupation, release, date) dated in a window: share_new = new
    incumbent-sourced statements (4.2's new task) / statements in the update; year of the date;
    post (0/1); E."""
    d = ups[ups.window.isin(["pre", "post"])].copy()
    d["nt"] = (d.new & d.incumbent).astype(float)
    g = d.groupby(["occ", "release", "date"]).agg(share_new=("nt", "mean"), n=("nt", "size"),
                                                   window=("window", "first")).reset_index()
    g["year"] = g.date.astype(str).str[:4].astype(int)
    g["post"] = (g.window == "post").astype(int)
    g["E"] = g.occ.map(E)
    return g[g.E.notna()]


def analyse_s1(updates: pd.DataFrame) -> dict:
    """S1: the panel (occupations updated in both windows; E x post, occupation and update-year
    effects, CR1 by occupation) and the cross-section by window (HC3)."""
    return {"panel": sec.s1_panel(updates), "cross_section": sec.s1_cross_section(updates),
            "n_updates": len(updates), "label": "secondary (corroborates H1)"}


# --------------------------------------------------------------------------- S2 (10.2)

def s2_frame(ai: dict, E: pd.Series, software: list[str]) -> pd.DataFrame:
    """ai: {year: frame(code, ai)} (valid normalised titles of the sample); group = exposure
    tercile (cut on the H1 units' E, unweighted as level_by_tercile) and the software group."""
    q = np.quantile(E.dropna(), [1 / 3, 2 / 3])
    rows = []
    for y, d in ai.items():
        e = d.code.map(E)
        t = np.where(e > q[1], "T3", np.where(e > q[0], "T2", "T1"))
        x = d.assign(year=int(y), occ=d.code, ai=d.ai.astype(float), tercile=t)
        rows.append(x[e.notna()])
    out = pd.concat(rows, ignore_index=True)
    out["software"] = out.occ.isin(software)
    return out


def analyse_s2(f: pd.DataFrame) -> dict:
    """Shares of AI-keyword titles by year and tercile and in the software group (CR1 by
    occupation), and the 2024 - 2019 difference in each (independent samples)."""
    by_t = sec.shares_by(f, "ai", ["year", "tercile"])
    sw = sec.shares_by(f[f.software], "ai", ["year"]).assign(tercile="software")
    tab = pd.concat([by_t, sw], ignore_index=True)
    diff = {}
    for t, g in tab.groupby("tercile"):
        g = g.set_index("year")
        if {2019, 2024} <= set(g.index):
            d = g.loc[2024, "share"] - g.loc[2019, "share"]
            se = float(np.hypot(g.loc[2024, "se"], g.loc[2019, "se"]))
            diff[t] = {"change": float(d), "se": se,
                       "ci95": (d - est.Z975 * se, d + est.Z975 * se)}
    return {"shares": tab.to_dict("records"), "change_2019_2024": diff,
            "label": "secondary, descriptive"}


# --------------------------------------------------------------------------- S3 (10.3)

def s3_items(titles: pd.DataFrame, per_new: int, seed: int) -> pd.DataFrame:
    """S3 items: distinct normalised titles of the 2024 sample by H1 unit (titles: code, norm,
    new); for each new title, `per_new` existing titles of the same unit drawn at random (seeded,
    without replacement while they last), as H2's comparators (implementation choice
    2026-11-07). Columns occ, title, is_new, pair_id."""
    rng = np.random.default_rng(seed)
    d = titles.drop_duplicates(["code", "norm"]).sort_values(["code", "norm"])
    rows = []
    pid = 0
    for code, g in d.groupby("code", sort=True):
        new, old = g[g.new], g[~g.new]
        if new.empty or old.empty:
            continue
        for t in new.norm:
            pid += 1
            rows.append({"occ": code, "title": t, "is_new": 1, "pair_id": pid})
            k = min(per_new, len(old))
            for c in rng.choice(old.norm.to_numpy(), size=k, replace=False):
                rows.append({"occ": code, "title": c, "is_new": 0, "pair_id": pid})
    return pd.DataFrame(rows)


def analyse_gap(items: pd.DataFrame, ratings: pd.DataFrame, delta: float, label: str) -> dict:
    """theta-type within-occupation gap (6.2's estimator, CR3) on rated items (item, score)."""
    d = items.merge(ratings[["item", "score"]], on="item").dropna(subset=["score"])
    f = est.within_gap(d.score.to_numpy(float), d.is_new.to_numpy(float), d.occ.to_numpy())
    f["margin"] = est.margin_position(f["ci90"], delta)
    f["unrated"] = int(len(items) - len(d))
    f["label"] = label
    return f


# --------------------------------------------------------------------------- S4 (4.5)

def analyse_s4(items: pd.DataFrame, reasons: pd.DataFrame) -> dict:
    """S4: share of each reason among new and existing H2 tasks (CR1 by occupation) and the
    new - existing difference (LPM, CR1). reasons: item, label. Descriptive."""
    d = items.merge(reasons[["item", "label"]], on="item").dropna(subset=["label"])
    out = {"n_items": len(d), "unparsed": int(len(items) - len(d)), "label": "descriptive"}
    for r in REASONS:
        x = d.assign(flag=(d.label == r).astype(float))
        out[r] = {"shares": sec.shares_by(x, "flag", ["is_new"]).to_dict("records"),
                  "difference": sec.share_difference(x, "flag", "is_new")}
    return out


# --------------------------------------------------------------------------- 10.8

def heterogeneity(w: pd.DataFrame, wage21: pd.Series, degree: pd.Series) -> dict:
    """H1 by OEWS May 2021 wage tercile (unweighted terciles across the H1 units) and by
    majority-degree occupation (2019 ACS share with a bachelor's degree or more > 0.5); beta_1
    within each subgroup (ppml_twosample) and BH at 10% over all five subgroup p-values."""
    wg = w.index.to_series().map(wage21)
    q = np.quantile(wg.dropna(), [1 / 3, 2 / 3])
    t = pd.Series(np.where(wg > q[1], "wage_T3", np.where(wg > q[0], "wage_T2", "wage_T1")),
                  index=w.index).where(wg.notna())
    dg = w.index.to_series().map(degree)
    m = pd.Series(np.where(dg > 0.5, "majority_degree", "not_majority_degree"),
                  index=w.index).where(dg.notna())
    parts = []
    for name, s in (("wage_tercile", t), ("degree", m)):
        r = sec.h1_by_group(w.assign(g=s).dropna(subset=["g"]), "g")
        parts.append(r.assign(split=name))
    tab = pd.concat(parts, ignore_index=True)
    tab["q_family"] = est.bh(tab.p.to_numpy())
    return {"table": tab.drop(columns="q").to_dict("records"), "wage_cuts": q.tolist(),
            "missing_wage": int(wg.isna().sum()), "missing_degree": int(dg.isna().sum()),
            "label": "secondary (BH family: heterogeneity)"}


# --------------------------------------------------------------------------- 12 and placebos

def h1_under(w: pd.DataFrame, E: pd.Series, rng: np.random.Generator, perms: int) -> dict:
    """H1 with another exposure measure in place of E: the fepois CR1 estimate and the
    studentised permutation p (as the record); units without the measure drop (counted)."""
    d = w.drop(columns="E").assign(E=w.index.to_series().map(E)).dropna(subset=["E"])
    long = pd.concat([pd.DataFrame({"occ": d.index, "t": 2019, "k": d.k0, "n": d.n0, "E": d.E}),
                      pd.DataFrame({"occ": d.index, "t": 2024, "k": d.k1, "n": d.n1, "E": d.E})])
    long = long[long.n > 0]
    long = long[long.groupby("occ").k.transform("sum") > 0]
    f = est.ppml_fepois(long, ["E"], 2024)["E"]
    f["permutation"] = est.permutation_p(d, "E", rng, perms)
    f["units"], f["dropped_no_measure"] = len(d), int(len(w) - len(d))
    return f


def measures(w: pd.DataFrame, Es: dict, names: tuple, rng: np.random.Generator, perms: int,
             label: str) -> dict:
    return {m: {**h1_under(w, Es[m], rng, perms), "label": label} for m in names}


def h3_no_exposure(w: pd.DataFrame, rng: np.random.Generator, c: dict) -> dict:
    """Robustness 9 for H3: the software term without the exposure term, same count-matched
    placebo sets as the record (6.3)."""
    d = w.reset_index().rename(columns={"index": "occ", "code": "occ"})
    donors = d[(d.S == 0) & (d.DS == 0) & (d.RS == 0)][["occ", "major", "k0"]]
    target = float(d.loc[d.S == 1, "k0"].sum())
    sets, info = est.placebo_sets_matched(donors, "major", "15", 3,
                                          c["inference"]["h3_random_sets"], rng, "k0", target,
                                          c["inference"].get("match_ratio", 2.0))
    ri = est.group_ri(w, "S", sets, [], ["DS", "RS"])
    return {"est": ri["est"], "ri_p": ri["p"], "n_placebo": ri["n_placebo"],
            "ci95": est.ri_interval_exact(ri["est"], ri["placebo"], 0.05),
            "ci90": est.ri_interval_exact(ri["est"], ri["placebo"], 0.10), "sets": info,
            "label": "robustness 9 (H3 without the exposure term; descriptive)"}


# --------------------------------------------------------------------------- 6, 7, 8 (H2)

def r6_items(emerging: pd.DataFrame, h2occ: list[str], window) -> pd.DataFrame:
    """Robustness 6: Emerging Tasks of category "New", incumbent-sourced, dated in the post
    window, in the H2 half of occupations; their comparators come from the Task Statements of the
    release where each first appears (implementation choice 2026-11-07: Emerging Tasks have no
    "release before")."""
    e = emerging[(emerging.category.astype(str).str.strip() == "New")
                 & (emerging.domain_source.astype(str).str.strip() == "Incumbent")
                 & emerging.occ.isin(h2occ)].copy()
    e = e[e.date.map(window) == "post"]
    from ailabor.analysis import p2_text as T
    e["task_id"] = -np.arange(1, len(e) + 1)
    e["prev_release"] = e.release
    e["ai_flag"] = e.text.map(T.ai_mention)
    return e


def r6_gap(k6: pd.DataFrame, ratings: pd.DataFrame, delta: float) -> dict:
    """Robustness 6 on the primary sample rule (flagged items and their comparators dropped)."""
    from ailabor.analysis import p2_text as T
    s = T.h2_sample(k6[k6.is_new == 1], k6[k6.is_new == 0], primary=True)
    return analyse_gap(s, ratings, delta, "robustness 6 (Emerging Tasks 'New')")


def r7_core(items: pd.DataFrame, ratings: pd.DataFrame, delta: float) -> dict:
    """Robustness 7: H2 (primary sample) with Core new tasks and Core comparators only."""
    from ailabor.analysis import p2_text as T
    d = items[items.task_type.astype(str).str.strip() == "Core"]
    s = T.h2_sample(d[d.is_new == 1], d[d.is_new == 0], primary=True)
    return analyse_gap(s, ratings, delta, "robustness 7 (Core tasks only)")


def r8_check(items: pd.DataFrame, check: pd.DataFrame, delta: float) -> dict:
    """Robustness 8a: H2 (primary sample) rated by the second model."""
    from ailabor.analysis import p2_text as T
    s = T.h2_sample(items[items.is_new == 1], items[items.is_new == 0], primary=True)
    return analyse_gap(s, check, delta, "robustness 8 (second rater model)")


def r8_human(items: pd.DataFrame, primary: pd.DataFrame, human: pd.Series, delta: float) -> dict:
    """Robustness 8b: new tasks scored by the primary rater, comparators by Eloundou et al.'s
    human labels where the comparator's Task ID has one (others dropped, counted); flagged:
    different raters."""
    from ailabor.analysis import p2_secondary as S
    from ailabor.analysis import p2_text as T
    s = T.h2_sample(items[items.is_new == 1], items[items.is_new == 0], primary=True)
    s = s.merge(primary[["item", "score"]], on="item", how="left")
    lab = s.task_id.astype(float).astype("Int64").map(human)
    hs = lab.map(lambda x: S.BETA_SCORE.get(x) if isinstance(x, str) else np.nan)
    s.loc[s.is_new == 0, "score"] = hs[s.is_new == 0]
    keep = s.score.notna()
    f = est.within_gap(s.score[keep].to_numpy(float), s.is_new[keep].to_numpy(float),
                       s.occ[keep].to_numpy())
    f["margin"] = est.margin_position(f["ci90"], delta)
    f["comparators_without_human_label"] = int(((s.is_new == 0) & ~keep).sum())
    f["label"] = "robustness 8 (comparators: Eloundou human labels; different raters, flagged)"
    return f


def noninc_report(items: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """4.2: non-incumbent new statements of the post window (Occupational Expert, Analyst,
    Analyst - Transition, AI/SME, others), rated the same way, reported separately: count and mean
    rated exposure with an occupation-clustered interval by Domain Source."""
    d = items.merge(ratings[["item", "score"]], on="item").dropna(subset=["score"])
    return {str(k): {**sec.mean_with_ci(g.score.to_numpy(float), g.occ.to_numpy()), "n": len(g)}
            for k, g in d.groupby("domain_source")}


# --------------------------------------------------------------------------- section 11

def magnitudes(w: pd.DataFrame, oews25: pd.DataFrame, wage21: pd.Series, res: dict,
               software: list[str], h4_group: dict, rng: np.random.Generator) -> dict:
    """Section 11 at May 2025 OEWS levels (H4: May 2019 group levels, as its formula states):
    H1 J1 by exposure tercile with the wage bill (intervals from normal draws of beta_1); H2 the
    shelter percentile and the wage bill of new-title employment above / below median exposure;
    H3 software new-title jobs at the estimate and the 95% bounds; H4 jobs and wage bill at the
    estimates and the 95% bounds (corners for the wage bill). Losses are also stated in worker
    units at May 2021 wages (wage bill / May 2021 mean wage of the occupations concerned)."""
    d = w.join(oews25, how="left")
    d = d[d.emp.notna() & (d.n1 > 0)]
    s24 = (d.k1 / d.n1).to_numpy(float)
    E = d.E.to_numpy(float)
    q = np.quantile(w.E, [1 / 3, 2 / 3])
    terc = np.where(E > q[1], 3, np.where(E > q[0], 2, 1))
    h1 = res["h1"]["fepois"]
    wage = d.wage.fillna(d.wage.mean()).to_numpy(float)
    j1 = est.j1_jobs(d.emp.to_numpy(float), s24, E, h1["est"], h1["se"], terc, wage, rng=rng)
    w21 = d.index.to_series().map(wage21)
    for k, r in j1.items():
        m = terc == k
        mw = float(np.average(w21[m].fillna(w21.mean()), weights=d.emp[m]))
        r["worker_units_may2021_wages"] = r["wage_bill"] / mw
    newemp = d.emp * s24
    med = np.median(w.E)
    th = res["h2"]["primary"]["est"]
    h2 = {"shelter_percentile": est.h2_shelter(th),
          "new_title_wage_bill_above_median_E": float((newemp * wage)[E > med].sum()),
          "new_title_wage_bill_below_median_E": float((newemp * wage)[E <= med].sum())}
    sw = d[d.index.isin(software)]
    share = float(sw.k1.sum() / sw.n1.sum()) if len(sw) and sw.n1.sum() > 0 else np.nan
    h3e = res["h3"]["fit"]["S"]["est"]
    h3 = {"jobs": est.h3_jobs(float(sw.emp.sum()), share, h3e),
          "jobs_ci95": tuple(est.h3_jobs(float(sw.emp.sum()), share, b) for b in res["h3"]["ci95"]),
          "software_emp_may2025": float(sw.emp.sum()), "new_title_share_2024": share}
    sw4 = res["h4"]["main"]["software"]
    h4 = {}
    if "est" in sw4.get("H4a", {}) and "est" in sw4.get("H4b", {}):
        e19, wg19 = h4_group["emp19"], h4_group["wage19"]
        a, b = sw4["H4a"], sw4["H4b"]
        h4 = est.h4_dollars(e19, wg19, a["est"], b["est"])
        corners = [est.h4_dollars(e19, wg19, x, y)["wage_bill"] for x in a["ci95"]
                   for y in b["ci95"]]
        h4.update({"jobs_ci95": tuple(est.h4_dollars(e19, wg19, x, 0.0)["jobs"]
                                      for x in a["ci95"]),
                   "wage_bill_ci95_corners": (min(corners), max(corners)),
                   "worker_units_may2021_wages": h4["wage_bill"] / h4_group["wage21"],
                   "levels": h4_group})
    return {"h1_j1_by_tercile": j1, "h2": h2, "h3": h3, "h4": h4,
            "label": "translations fixed in section 11; composition from S7 (who loses)"}
