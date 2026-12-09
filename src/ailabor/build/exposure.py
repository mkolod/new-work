"""Occupation exposure measures on IPUMS OCC2010, for the treatment of the lost job (Paper 3).

Measures (raw files and terms in config/sources.yaml):
- aioe: Felten, Raj & Seamans (2021) AI Occupational Exposure, SOC 2010. Built before 2022.
- eloundou_{gpt4,human}_{alpha,beta,gamma}: Eloundou et al. (2024) occupation scores, O*NET-SOC 2019.
  Rated in 2023 on O*NET 27.2 task text; kept as primary under docs/decisions.md (2026-10-24).
- elotask_{all,pre2022}_{gpt4,human}_{alpha,beta,gamma}: the same rubric recomputed from Eloundou's
  task labels (full_labelset.tsv) over all rated tasks, and over only the tasks whose text is
  word-for-word in O*NET 26.1 (Nov 2021). Compare the two with each other, not with the published
  scores: the task-file recomputation matches occ_level.csv closely (r ~ 0.997) but not exactly.
- sml, sml_sd: Brynjolfsson, Mitchell & Rock (2018) Suitability for Machine Learning, rebuilt from
  their DWA crowd ratings as cfProcessor_AEAPnP.py does, on O*NET 22.0 (Oct 2017), whose tasks and
  DWA links the ratings match exactly. sml is the mean of the 20 rubric items (1-5, higher = more
  suitable); sml_sd is the script's within-occupation dispersion, sqrt of the mean over items of the
  importance-weighted variance across tasks. Rated 2016-17, so fixed before 2022 by construction.
- webb_pct_{ai,software,robot}: Webb (2019) patent-based exposure percentiles (data page v0.2,
  occ1990dd), to OCC2010 through the Autor-Dorn census -> occ1990dd crosswalk, weighted by Webb's
  ACS 2010 labour-supply weights. webb_{ai,software,robot}: the v0.1 raw scores (O*NET-SOC 2010),
  through the SOC route like the other measures. Patents to 2019, so fixed before 2022.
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


def occ2010_employment(weights: pd.Series, patterns: pd.DataFrame,
                       census_to_occ2010: pd.DataFrame) -> pd.Series:
    """OEWS employment summed to OCC2010 cells (SOC 2018 codes via the Census 2018 patterns)."""
    socs = pd.DataFrame({"soc": weights.index, "emp": weights.values}).dropna()
    d = (socs.merge(match_soc(socs.soc, patterns)[["soc", "census"]], on="soc")
         .merge(census_to_occ2010[["census", "occ2010"]], on="census"))
    return d.groupby("occ2010").emp.sum().rename("occ2010_emp_oews2021")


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


SML_ITEMS = ["q3", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q19", "q20",
             "q21", "q22", "q23", "q1", "q2", "q4", "qD"]  # SML block, then measurability block


def sml_dwa(ratings: pd.DataFrame, physical: pd.DataFrame) -> pd.DataFrame:
    """BMR DWA-level item scores from rater-level answers (cfProcessor_AEAPnP.py lines 86-101).

    Keeps raters with understand > 2; drops rows whose q1-q21 answers have zero variance (one answer
    throughout; not applied to the two physical questions); takes the median per item and DWA;
    reverses q22-q23 (6 - median, so 5 = not physical); qD = max of the medians of q15-q18.
    """
    q = [f"q{i}" for i in range(1, 22)]
    r = ratings[ratings.understand > 2]
    r = r[r[q].var(axis=1) != 0]  # NaN variance (one answer or none) is kept, as in the script
    med = r.groupby("dwa_id")[q].median()
    ph = physical[physical.understand > 2].groupby("dwa_id")[["q22", "q23"]].median()
    med["qD"] = med[["q15", "q16", "q17", "q18"]].max(axis=1)
    return med.join(6.0 - ph, how="inner").reset_index()


def sml_onet(dwa: pd.DataFrame, tasks_to_dwas: pd.DataFrame,
             task_ratings: pd.DataFrame) -> pd.DataFrame:
    """O*NET-SOC sml and sml_sd from DWA item scores (script lines 104-165).

    Task item score = mean over its rated DWAs; occupation item score = importance-weighted mean
    over its tasks (IM ratings, weights summing to 1 within occupation; tasks with no DWA link or no
    rated DWA are left out, so their weight goes to the rest). sml = mean of the 20 items; sml_vm =
    mean over items of the weighted variance across tasks (sml_sd = its square root).
    """
    items = list(SML_ITEMS)
    t = (tasks_to_dwas[["Task ID", "DWA ID"]].merge(dwa, left_on="DWA ID", right_on="dwa_id")
         .groupby("Task ID")[items].mean())
    im = task_ratings[task_ratings["Scale ID"] == "IM"][["O*NET-SOC Code", "Task ID", "Data Value"]]
    d = im.merge(t.dropna(how="all").reset_index(), on="Task ID")
    d["w"] = d["Data Value"] / d.groupby("O*NET-SOC Code")["Data Value"].transform("sum")
    g = d.groupby("O*NET-SOC Code")
    mean = pd.DataFrame({c: g.apply(lambda x, c=c: (x[c] * x.w).sum(), include_groups=False)
                         for c in items})
    dev = d[items] - mean.loc[d["O*NET-SOC Code"]].values
    var = (dev ** 2).mul(d.w, axis=0).groupby(d["O*NET-SOC Code"]).sum()
    return pd.DataFrame({"sml": mean.mean(axis=1), "sml_vm": var.mean(axis=1),
                         "sml_n_tasks": g.size()}).reset_index()


def sml_soc(onet: pd.DataFrame) -> pd.DataFrame:
    """O*NET-SOC -> 6-digit SOC (unweighted means, script line 195); sml_sd = sqrt(mean sml_vm)."""
    d = onet.assign(soc=onet["O*NET-SOC Code"].str[:7]).groupby("soc", as_index=False)[
        ["sml", "sml_vm"]].mean()
    return d.assign(sml_sd=np.sqrt(d.sml_vm)).drop(columns="sml_vm")


def webb_occ1990dd_to_occ2010(v2: pd.DataFrame, xw: pd.DataFrame,
                              census_to_occ2010: pd.DataFrame) -> pd.DataFrame:
    """Webb v0.2 occ1990dd percentiles -> OCC2010, weighted by lswt2010 over distinct occ1990dd.

    xw: Autor-Dorn census 2010 code (occ) -> occ1990dd. Each occ1990dd counts once per cell even if
    several of the cell's census codes map to it.
    """
    cols = ["pct_ai", "pct_software", "pct_robot"]
    d = (xw.assign(census=xw.occ.astype(str).str.zfill(4))
         .merge(census_to_occ2010[["census", "occ2010"]], on="census")[["occ2010", "occ1990dd"]]
         .drop_duplicates().merge(v2[["occ1990dd", "lswt2010", *cols]], on="occ1990dd"))

    def cell(g: pd.DataFrame) -> pd.Series:
        out = {f"webb_{c}": np.average(g[c].dropna(), weights=g.lswt2010[g[c].notna()])
               if g[c].notna().any() else np.nan for c in cols}
        return pd.Series(out | {"webb_n_occ1990dd": g.occ1990dd.nunique()})

    return d.groupby("occ2010").apply(cell, include_groups=False).reset_index()


def webb_soc(v1: pd.DataFrame) -> pd.DataFrame:
    """Webb v0.1 O*NET-SOC raw scores -> 6-digit SOC means (unweighted, as eloundou_soc)."""
    ren = {f"{k}_score": f"webb_{k}" for k in ("ai", "software", "robot")}
    d = v1.rename(columns=ren).assign(soc=v1.onetsoccode.str[:7])
    return d.groupby("soc", as_index=False)[list(ren.values())].mean()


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

    sml_dir = io.latest_pull("bmr_sml")
    sml_zip, onet22_f = sml_dir / "114436-V1.zip", io.latest_pull("onet_db") / "db_22_0_text.zip"
    with zipfile.ZipFile(sml_zip) as z:
        ratings = pd.read_csv(z.open("cf_report_DWAS_input.csv"))
        physical = pd.read_csv(z.open("cf_report_DWAS_physical_input.csv"))
    with zipfile.ZipFile(onet22_f) as z:
        t2d = pd.read_csv(z.open("db_22_0_text/Tasks to DWAs.txt"), sep="\t")
        tr = pd.read_csv(z.open("db_22_0_text/Task Ratings.txt"), sep="\t")
    dwa = sml_dwa(ratings, physical)
    sml_on = sml_onet(dwa, t2d, tr)
    task_pct = (t2d.merge(dwa, left_on="DWA ID", right_on="dwa_id").groupby("Task ID")[SML_ITEMS]
                .mean().mean(axis=1).quantile([0.5, 0.75, 0.9]).round(3).tolist())
    print(f"SML: {len(dwa):,} DWAs rated, {len(sml_on):,} O*NET-SOC codes; task-level 50/75/90th "
          f"percentiles {task_pct} (script's hard-coded cutoffs 3.45 / 3.675 / 3.85)")
    sml_occ = to_occ2010(sml_soc(sml_on), [(p10, c10), (p18, c18)], w, cells, "sml")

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

    webb_dir = io.latest_pull("webb_patents")
    v2 = pd.read_csv(webb_dir / "exposure_by_occ1990dd_lswt2010.csv")
    v1 = pd.read_stata(webb_dir / "final_df_out.dta")
    webb2 = webb_occ1990dd_to_occ2010(v2, xw, c10)
    webb1 = to_occ2010(webb_soc(v1), [(p10, c10), (p18, c18)], w, cells, "webb")
    webb = webb1.merge(webb2, on="occ2010", how="outer")

    exp = (pd.DataFrame({"occ2010": sorted(set(occ_seen.occ2010) | set(aioe_occ.occ2010)
                                            | set(elo_occ.occ2010) | set(sml_occ.occ2010)
                                            | set(webb.occ2010) | set(ad.occ2010))})
           .merge(aioe_occ, on="occ2010", how="left").merge(elo_occ, on="occ2010", how="left")
           .merge(sml_occ, on="occ2010", how="left").merge(webb, on="occ2010", how="left")
           .merge(ad, on="occ2010", how="left")
           .merge(task_occ[0], on="occ2010", how="left").merge(task_occ[1], on="occ2010", how="left"))
    exp["occ2010"] = exp.occ2010.astype(int)
    # Cell employment, for standardizing exposure outside any estimation sample (p3 pre-registration).
    exp = exp.merge(occ2010_employment(w, p18, c18).reset_index(), on="occ2010", how="left")
    out = interim / "exposure_occ2010.parquet"
    io.write_parquet(exp, out, [aioe_f, elo_f, fl_f, onet_f, oews_f, sml_zip, onet22_f,
                                webb_dir / "exposure_by_occ1990dd_lswt2010.csv",
                                webb_dir / "final_df_out.dta",
                                ad_dir / "occ1990dd_task_alm.zip", ad_dir / "occ2010_occ1990dd.zip"])

    for col in ("aioe", "eloundou_human_beta", "sml", "webb_ai", "webb_pct_ai", "ad_rti"):
        have = set(exp.loc[exp[col].notna(), "occ2010"])
        print(f"{col}: {len(have & cells)} of {len(cells)} CPS OCC2010 codes scored; missing: "
              f"{sorted(cells - have)}")
    r = exp[["elotask_all_human_beta", "elotask_pre2022_human_beta",
             "eloundou_human_beta"]].corr(method="spearman").round(3)
    print(f"Spearman on OCC2010, human beta: all vs pre-2022 tasks "
          f"{r.iloc[0, 1]}, task-file vs published {r.iloc[0, 2]}")
    r = exp[["sml", "aioe", "eloundou_human_beta", "eloundou_gpt4_beta", "ad_rti"]].corr(
        method="spearman").round(2)
    print(f"Spearman on OCC2010, sml vs: {r.loc['sml'].drop('sml').to_dict()}")
    r = exp[["webb_pct_ai", "webb_ai", "webb_pct_software", "webb_software", "webb_pct_robot",
             "webb_robot"]].corr(method="spearman").round(2)
    print(f"Spearman on OCC2010, Webb v0.2 vs v0.1: ai {r.iloc[0, 1]}, software {r.iloc[2, 3]}, "
          f"robot {r.iloc[4, 5]}")
    r = exp[["webb_pct_ai", "aioe", "eloundou_human_beta", "sml", "ad_rti"]].corr(
        method="spearman").round(2)
    print(f"Spearman on OCC2010, webb_pct_ai vs: {r.loc['webb_pct_ai'].drop('webb_pct_ai').to_dict()}")
    for p in ("aioe", "eloundou", "sml", "webb"):
        print(f"{p} route counts: {exp[f'{p}_route'].value_counts().to_dict()}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
