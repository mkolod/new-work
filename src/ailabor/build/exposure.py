"""Occupation exposure measures on IPUMS OCC2010, for the treatment of the lost job (Paper 3).

Measures (raw files and terms in config/sources.yaml):
- aioe: Felten, Raj & Seamans (2021) AI Occupational Exposure, SOC 2010. Built before 2022.
- eloundou_{gpt4,human}_{alpha,beta,gamma}: Eloundou et al. (2024) occupation scores, O*NET-SOC 2019.
  Rated in 2023 on O*NET 27.2 task text; kept as primary under docs/decisions.md (2026-10-24).
- elotask_{all,pre2022}_{gpt4,human}_{alpha,beta,gamma}: the same rubric recomputed from Eloundou's
  task labels (full_labelset.tsv) over all rated tasks, and over only the tasks whose text is
  word-for-word in O*NET 26.1 (Nov 2021). Compare the two with each other, not with the published
  scores: the task-file recomputation matches occ_level.csv closely (r ~ 0.997) but not exactly.
- ad_task_{abstract,routine,manual}, ad_rti: Autor & Dorn (2013) task content by occ1990dd, a
  non-AI routine-task benchmark. RTI = ln(routine) - ln(manual) - ln(abstract).

Aggregation: SOC scores go to Census codes (most specific SOC pattern, ailabor.build.crosswalks) and
on to OCC2010, as the employment-weighted mean over the SOC codes in each OCC2010 cell. Weights are
BLS OEWS May 2021 national employment (before ChatGPT); a SOC code without an OEWS count gets the
mean weight of its cell, and the share of such weight is reported (*_wt_imputed). Eloundou
O*NET-SOC codes are first averaged to 6-digit SOC (unweighted: O*NET has no employment counts).

Output: data/interim/p3/exposure_occ2010.parquet. Run: python -m ailabor.build.exposure
"""
from __future__ import annotations

import io as _io
import zipfile

import numpy as np
import pandas as pd

from ailabor.build.crosswalks import match_soc
from ailabor.utils import io

# --- pure functions (unit-tested) ----------------------------------------------------------------

def oews_weights(oews: pd.DataFrame) -> pd.Series:
    """Detailed-occupation national employment by SOC code (OEWS flat file)."""
    d = oews[(oews.O_GROUP == "detailed") & (oews.AREA_TYPE.astype(str) == "1")]
    emp = pd.to_numeric(d.TOT_EMP.astype(str).str.replace(",", ""), errors="coerce")
    return pd.Series(emp.values, index=d.OCC_CODE.values, name="emp")


def aggregate(scores: pd.DataFrame, soc_to_census: pd.DataFrame, census_to_occ2010: pd.DataFrame,
              weights: pd.Series, prefix: str) -> pd.DataFrame:
    """Employment-weighted mean of SOC-level scores within OCC2010 cells.

    scores: column soc plus score columns. soc_to_census: soc, census. census_to_occ2010: census,
    occ2010. Returns occ2010, the score columns, {prefix}_n_soc and {prefix}_wt_imputed.
    """
    cols = [c for c in scores.columns if c != "soc"]
    d = (scores.merge(soc_to_census[["soc", "census"]], on="soc")
         .merge(census_to_occ2010[["census", "occ2010"]], on="census"))
    d["w"] = d.soc.map(weights)
    d["imputed"] = d.w.isna()
    d["w"] = d.w.fillna(d.groupby("occ2010").w.transform("mean")).fillna(1.0)

    def cell(g: pd.DataFrame) -> pd.Series:
        out = {c: np.average(g[c], weights=g.w) if g[c].notna().all()
               else np.average(g[c].dropna(), weights=g.w[g[c].notna()]) if g[c].notna().any()
               else np.nan for c in cols}
        out[f"{prefix}_n_soc"] = g.soc.nunique()
        out[f"{prefix}_wt_imputed"] = g.w[g.imputed].sum() / g.w.sum()
        return pd.Series(out)

    return d.groupby("occ2010").apply(cell, include_groups=False).reset_index()


def group_fill(scores: pd.DataFrame, patterns: pd.DataFrame, census_to_occ2010: pd.DataFrame,
               weights: pd.Series, cells, prefix: str) -> pd.DataFrame:
    """Scores for OCC2010 cells no SOC code reaches, from the SOC group their Census codes name.

    Residual Census codes ("all other", xx-xx99) are never scored by the measures. Each such cell
    takes the employment-weighted mean of the scored SOC codes in the broad group of its Census
    SOC pattern (first 6 characters, e.g. 21-209), else the minor group (21-20), else the major
    group (21-). Rows carry {prefix}_n_soc and {prefix}_wt_imputed like aggregate().
    """
    cols = [c for c in scores.columns if c != "soc"]
    pat = patterns.merge(census_to_occ2010[["census", "occ2010"]], on="census")
    pat = pat[pat.occ2010.isin(cells)]
    rows = []
    for occ, g in pat.groupby("occ2010"):
        for width in (6, 5, 3):
            prefixes = {str(s)[:width] for s in g.soc}
            hit = scores[scores.soc.str[:width].isin(prefixes)]
            if len(hit):
                w = hit.soc.map(weights)
                imputed = w.isna()
                w = w.fillna(w.mean()).fillna(1.0)
                row = {"occ2010": occ, **{c: np.average(hit[c], weights=w) for c in cols},
                       f"{prefix}_n_soc": hit.soc.nunique(),
                       f"{prefix}_wt_imputed": w[imputed].sum() / w.sum(),
                       f"{prefix}_group_width": width}
                rows.append(row)
                break
    return pd.DataFrame(rows)


def to_occ2010(scores: pd.DataFrame, routes: list[tuple[pd.DataFrame, pd.DataFrame]],
               weights: pd.Series, cells, prefix: str) -> pd.DataFrame:
    """Scores on OCC2010 by the first route that reaches each cell, then group means.

    routes: (Census SOC patterns, Census -> OCC2010) pairs, the measure's own SOC vintage first.
    {prefix}_route records which: 0, 1, ... for direct routes, "group" for group_fill.
    """
    parts, done = [], set()
    for i, (patterns, c2o) in enumerate(routes):
        a = aggregate(scores, match_soc(scores.soc, patterns), c2o, weights, prefix)
        a = a[~a.occ2010.isin(done)].assign(**{f"{prefix}_route": str(i)})
        parts.append(a)
        done |= set(a.occ2010)
    for patterns, c2o in routes:
        g = group_fill(scores, patterns, c2o, weights, set(cells) - done, prefix)
        if len(g):
            parts.append(g.assign(**{f"{prefix}_route": "group"}))
            done |= set(g.occ2010)
    return pd.concat(parts, ignore_index=True)


def eloundou_soc(occ_level: pd.DataFrame) -> pd.DataFrame:
    """O*NET-SOC occupation scores -> 6-digit SOC means, renamed eloundou_{gpt4,human}_{a,b,g}."""
    ren = {f"dv_rating_{k}": f"eloundou_gpt4_{k}" for k in ("alpha", "beta", "gamma")}
    ren |= {f"human_rating_{k}": f"eloundou_human_{k}" for k in ("alpha", "beta", "gamma")}
    d = occ_level.rename(columns=ren)
    d["soc"] = d["O*NET-SOC Code"].str[:7]
    return d.groupby("soc", as_index=False)[list(ren.values())].mean()


def _norm(text) -> str:
    return " ".join(str(text).split()).lower()


def unchanged_since(labels: pd.DataFrame, statements: pd.DataFrame) -> pd.Series:
    """True where a rated task's ID exists in an older O*NET release with the same text."""
    old = dict(zip(statements["Task ID"], statements["Task"].map(_norm), strict=True))
    return pd.Series([old.get(t) == _norm(x) for t, x in zip(labels["Task ID"], labels["Task"],
                                                             strict=True)], index=labels.index)


def task_scores(labels: pd.DataFrame, keep: pd.Series, prefix: str) -> pd.DataFrame:
    """Eloundou rubric from task labels (E0/E1/E2) -> 6-digit SOC scores over the kept tasks.

    alpha = share E1, beta = share E1 + half share E2, gamma = share E1 or E2; averaged over tasks
    within O*NET-SOC, then over O*NET-SOC codes within SOC (as eloundou_soc does).
    """
    d = labels[keep]
    out = {}
    for rater, col in (("gpt4", "gpt4_exposure"), ("human", "human_exposure_agg")):
        e1, e2 = (d[col] == "E1").astype(float), (d[col] == "E2").astype(float)
        out |= {f"{prefix}_{rater}_alpha": e1, f"{prefix}_{rater}_beta": e1 + 0.5 * e2,
                f"{prefix}_{rater}_gamma": e1 + e2}
    t = pd.DataFrame(out).assign(onet=d["O*NET-SOC Code"].values)
    t = t.groupby("onet").mean()
    t["soc"] = t.index.str[:7]
    return t.groupby("soc", as_index=False).mean()


def rti(abstract, routine, manual):
    """Autor-Dorn routine task intensity; missing where a component is not positive."""
    a, r, m = (pd.Series(x, dtype=float) for x in (abstract, routine, manual))
    ok = (a > 0) & (r > 0) & (m > 0)
    return (np.log(r.where(ok)) - np.log(m.where(ok)) - np.log(a.where(ok)))


# --- builder -------------------------------------------------------------------------------------

def main() -> None:
    interim = io.paths()["interim"] / "p3"
    p18 = pd.read_parquet(interim / "census2018_soc_patterns.parquet")
    p10 = pd.read_parquet(interim / "census2010_soc_patterns.parquet")
    c18 = pd.read_parquet(interim / "census2018_to_occ2010.parquet").rename(
        columns={"census2018": "census"})
    c10 = pd.read_parquet(interim / "census2010_to_occ2010.parquet").rename(
        columns={"census2010": "census"})
    occ_seen = pd.read_parquet(interim / "cps_occ_to_occ2010.parquet")

    oews_f = io.latest_pull("oews_2021_national") / "national_May2021_dl.csv"
    w = oews_weights(pd.read_csv(oews_f, dtype=str, encoding="utf-8-sig"))

    aioe_f = io.latest_pull("felten_aioe") / "AIOE_DataAppendix.xlsx"
    aioe = pd.read_excel(aioe_f, sheet_name="Appendix A").rename(
        columns={"SOC Code": "soc", "AIOE": "aioe"})[["soc", "aioe"]]
    # Cells to cover: every OCC2010 code IPUMS assigns in the extract, except never-worked / NIU.
    cells = set(occ_seen.occ2010) - {9920, 9999}
    aioe_occ = to_occ2010(aioe, [(p10, c10), (p18, c18)], w, cells, "aioe")

    elo_f = io.latest_pull("eloundou_gpts") / "occ_level.csv"
    elo = eloundou_soc(pd.read_csv(elo_f))
    elo_occ = to_occ2010(elo, [(p18, c18), (p10, c10)], w, cells, "eloundou")

    # Task-text vintage check: recompute over all rated tasks and over tasks unchanged since 26.1.
    fl_f = io.latest_pull("eloundou_gpts") / "full_labelset.tsv"
    onet_f = io.latest_pull("onet_db") / "db_26_1_text.zip"
    labels = pd.read_csv(fl_f, sep="\t", index_col=0)
    with zipfile.ZipFile(onet_f) as z:
        t26 = pd.read_csv(z.open("db_26_1_text/Task Statements.txt"), sep="\t")
    same = unchanged_since(labels, t26)
    print(f"Eloundou tasks with identical text in O*NET 26.1: {same.mean():.1%} of {len(same):,}")
    task_occ = []
    for name, keep in (("elotask_all", pd.Series(True, index=labels.index)),
                       ("elotask_pre2022", same)):
        sc = task_scores(labels, keep, name)
        task_occ.append(to_occ2010(sc, [(p18, c18), (p10, c10)], w, cells, name))

    ad_dir = io.latest_pull("autor_dorn_tasks")
    with zipfile.ZipFile(ad_dir / "occ1990dd_task_alm.zip") as z:
        tasks = pd.read_stata(_io.BytesIO(z.read("occ1990dd_task_alm.dta")))
    with zipfile.ZipFile(ad_dir / "occ2010_occ1990dd.zip") as z:
        xw = pd.read_stata(_io.BytesIO(z.read("occ2010_occ1990dd.dta")))
    tasks["ad_rti"] = rti(tasks.task_abstract, tasks.task_routine, tasks.task_manual).values
    ad = (xw.assign(census=xw.occ.astype(str).str.zfill(4))
          .merge(tasks, on="occ1990dd").merge(c10, on="census"))
    ad = ad.groupby("occ2010").agg(
        ad_task_abstract=("task_abstract", "mean"), ad_task_routine=("task_routine", "mean"),
        ad_task_manual=("task_manual", "mean"), ad_rti=("ad_rti", "mean"),
        ad_n_occ1990dd=("occ1990dd", "nunique")).reset_index()

    exp = (pd.DataFrame({"occ2010": sorted(set(occ_seen.occ2010) | set(aioe_occ.occ2010)
                                            | set(elo_occ.occ2010) | set(ad.occ2010))})
           .merge(aioe_occ, on="occ2010", how="left").merge(elo_occ, on="occ2010", how="left")
           .merge(ad, on="occ2010", how="left")
           .merge(task_occ[0], on="occ2010", how="left").merge(task_occ[1], on="occ2010", how="left"))
    exp["occ2010"] = exp.occ2010.astype(int)
    out = interim / "exposure_occ2010.parquet"
    io.write_parquet(exp, out, [aioe_f, elo_f, fl_f, onet_f, oews_f,
                                ad_dir / "occ1990dd_task_alm.zip", ad_dir / "occ2010_occ1990dd.zip"])

    for col in ("aioe", "eloundou_human_beta", "ad_rti"):
        have = set(exp.loc[exp[col].notna(), "occ2010"])
        print(f"{col}: {len(have & cells)} of {len(cells)} CPS OCC2010 codes scored; missing: "
              f"{sorted(cells - have)}")
    r = exp[["elotask_all_human_beta", "elotask_pre2022_human_beta",
             "eloundou_human_beta"]].corr(method="spearman").round(3)
    print(f"Spearman on OCC2010, human beta: all vs pre-2022 tasks "
          f"{r.iloc[0, 1]}, task-file vs published {r.iloc[0, 2]}")
    for p in ("aioe", "eloundou"):
        print(f"{p} route counts: {exp[f'{p}_route'].value_counts().to_dict()}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
