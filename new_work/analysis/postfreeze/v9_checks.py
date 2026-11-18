"""Paper 2, v9 post-freeze checks (docs/decisions.md, 2026-11-16: V9-1, V9-5, V9-6). Light CPU, no new ratings.
V9-1 theta without the 30 same-occupation reintroductions (three samples); V9-5 estimator-aligned paired errors on the
134 jointly rated items; V9-6 row-by-row account of the type-standardised sensitivity (177 -> 153) and the fully
supported subset. Writes v9_checks.json and v9_typeweights.csv (no text). Prints aggregates only.

Usage (from the repository root): PYTHONPATH=src taskset -c 5 python papers/p2_new_work/analysis/postfreeze/v9_checks.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

HERE = Path(__file__).resolve().parent
INT = Path("data/interim/p2")
SC = {"E0": 0.0, "E1": 1.0, "E2": 0.5, "E3": 0.5}


def theta(df: pd.DataFrame, y: str = "score", w: str | None = None) -> dict:
    """Estimator of record: OLS with occupation effects, CR3 by occupation (pyfixest), t(G-1)."""
    m = pf.feols(f"{y} ~ is_new | occ", data=df, weights=w, vcov={"CRV3": "occ"})
    t = m.tidy().loc["is_new"]
    # occupations with a within contrast
    has = df.groupby("occ").is_new.agg(lambda s: s.nunique() > 1)
    G = int(has.sum())
    b, se = float(t["Estimate"]), float(t["Std. Error"])
    q90, q95 = stats.t.ppf(0.95, G - 1), stats.t.ppf(0.975, G - 1)
    sub = df[df.occ.isin(has[has].index)]
    return {"est": b, "se": se, "ci90": [b - q90 * se, b + q90 * se], "ci95": [b - q95 * se, b + q95 * se],
            "N": int(len(sub)), "new": int((sub.is_new == 1).sum()), "comp": int((sub.is_new == 0).sum()), "G": G}


def main() -> None:
    out: dict = {"label": "post-freeze v9 checks (docs/decisions.md 2026-11-16), exploratory"}
    key = pd.read_parquet(INT / "h2_items_key.parquet")
    prim = pd.read_parquet(INT / "ratings/h2_exposure_primary.parquet")
    items = key.merge(prim[["item", "score"]], on="item")
    items["task_type"] = items.task_type.astype(str).str.strip()
    out["theta_primary_check"] = theta(items)

    # ---- V9-1 without the reintroductions ---------------------------------------------------------------------------
    nd = pd.read_csv(HERE / "h2_novelty_dated.csv", comment="#", dtype={"task_id": str})
    re_ids = set(nd.loc[nd.same_class == "near-duplicate", "task_id"])
    new = items[items.is_new == 1]
    new_ids = set(new.task_id.astype(str))
    assert re_ids <= new_ids and len(re_ids) == 30
    is_re_new = (items.is_new == 1) & items.task_id.astype(str).isin(re_ids)
    is_re_comp = (items.is_new == 0) & items.pair_id.astype(str).isin(re_ids)
    a = items[~is_re_new & ~is_re_comp]
    keep_occ = set(items[(items.is_new == 1) & ~is_re_new].occ)
    b = items[~is_re_new & items.occ.isin(keep_occ)]
    c = items[is_re_new | is_re_comp]
    out["without_reintroductions"] = {
        "a_paired_comparators": theta(a), "b_all_comparators_of_remaining_occupations": theta(b),
        "c_reintroductions_only_paired": theta(c),
        "occupations_with_a_reintroduction": int(items[is_re_new].occ.nunique()),
        "occupations_with_only_reintroductions": int(len(set(items[is_re_new].occ) - keep_occ))}

    # ---- V9-5 estimator-aligned paired errors -----------------------------------------------------------------------
    ak = pd.read_parquet(INT / "author/key.parquet")
    ar = json.loads((INT / "author/ratings_author.json").read_text())
    ak["author"] = ak["item"].map(lambda k: SC.get(ar[k]["label"]) if k in ar else np.nan)
    j = ak[ak["set"] == "h2"].merge(items[["item", "score", "occ", "task_id", "task_type", "pair_id"]],
                                    left_on="source_item", right_on="item", suffixes=("_a", ""))
    j = j.rename(columns={"is_new_a": "is_new"}) if "is_new_a" in j else j
    assert j.author.notna().all() and len(j) == 134
    j["err"] = j.score - j.author
    comp_all = items[items.is_new == 0]
    jc = j[j.is_new == 0]
    occ_new = set(items[items.is_new == 1].occ)
    dup = jc.duplicated(["occ", "task_id"], keep=False)
    rep_groups = jc[dup].groupby(["occ", "task_id"]).author.agg(["size", "nunique"])
    pe = {
        "theta_model_scores": theta(j, "score"), "theta_author_scores": theta(j, "author"),
        "error_regression": theta(j, "err"),
        "error_regression_repeats_dropped": theta(j[~((j.is_new == 0) & j.duplicated(["occ", "task_id"]))], "err"),
        "raw_means": {"new": float(j[j.is_new == 1].err.mean()), "comparator": float(jc.err.mean()),
                      "difference": float(j[j.is_new == 1].err.mean() - jc.err.mean())},
        "selection": {
            "rule": "simple random sample without replacement of 75 of the 118 comparator rows (author_subsample.draw, seed A.SEED); not stratified by occupation",
            "occupations_with_new_tasks": len(occ_new),
            "occupations_with_a_sampled_comparator": int(jc.occ.nunique()),
            "occupations_without_a_sampled_comparator": int(len(occ_new - set(jc.occ))),
            "sampled_comparators_per_occupation_vs_all": {
                "corr": float(pd.concat([jc.groupby("occ").size(), comp_all.groupby("occ").size()], axis=1).fillna(0).corr().iloc[0, 1])},
            "repeated_statement_rows_among_75": int(dup.sum()),
            "repeated_statements_among_75": int(len(rep_groups)),
            "repeats_rated_alike_by_author": int((rep_groups["nunique"] == 1).sum()),
            "repeat_rows_in_all_118": int(comp_all.duplicated(["occ", "task_id"]).sum())},
        "transport_assumption": "errors missing at random given occupation and task type (the 43 unsampled comparators)"}
    out["paired_errors_aligned"] = pe

    # ---- V9-6 type-standardised account ------------------------------------------------------------------------------
    d = items.copy()
    d["w"] = 1.0
    unsupported = []
    for occ, g in d.groupby("occ"):
        nmix = g[g.is_new == 1].task_type.value_counts(normalize=True)
        cmix = g[g.is_new == 0].task_type.value_counts(normalize=True)
        if not set(nmix.index) <= set(cmix.index):
            unsupported.append({"occ": occ, "new_types": g[g.is_new == 1].task_type.value_counts().to_dict(),
                                "comparator_types": g[g.is_new == 0].task_type.value_counts().to_dict()})
            continue
        for i in g.index[g.is_new == 0]:
            d.at[i, "w"] = nmix.get(d.at[i, "task_type"], 0.0) / cmix[d.at[i, "task_type"]]
    zero = d[d.w == 0]
    tw = d[["occ", "item", "is_new", "task_type", "w"]].copy()
    tw["unsupported_occupation"] = tw.occ.isin({u["occ"] for u in unsupported})
    tw.to_csv(HERE / "v9_typeweights.csv", index=False)
    # implied occupation weights: n_new * W / (n_new + W), W = sum of comparator weights (primary: W = n_comp)
    ow = []
    for occ, g in d.groupby("occ"):
        m = int((g.is_new == 1).sum()); cnt = int((g.is_new == 0).sum()); W = float(g[g.is_new == 0].w.sum())
        ow.append({"occ": occ, "n_new": m, "n_comp": cnt, "sum_comp_weights": W,
                   "w_primary": m * cnt / (m + cnt), "w_wls": m * W / (m + W) if W > 0 else 0.0})
    ow = pd.DataFrame(ow)
    ow["w_primary"] /= ow.w_primary.sum(); ow["w_wls"] /= ow.w_wls.sum()
    sup = d[~d.occ.isin({u["occ"] for u in unsupported})]
    out["type_standardised_account"] = {
        "rows_total": int(len(d)), "rows_zero_weight": int(len(zero)),
        "zero_weight_rows_by_type": zero.task_type.value_counts().to_dict(),
        "zero_weight_rows_occupations": int(zero.occ.nunique()),
        "rows_in_fit": int((d.w > 0).sum()),
        "unsupported_occupations": unsupported,
        "comparator_weight_sums_equal_counts": bool(np.allclose(ow.sum_comp_weights, ow.n_comp)),
        "max_abs_occupation_weight_change": float((ow.w_wls - ow.w_primary).abs().max()),
        "theta_type_standardised_hybrid": theta(d[d.w > 0], w="w"),
        "supported_subset_primary_estimator": theta(sup),
        "supported_subset_type_standardised": theta(sup[sup.w > 0], w="w"),
        "weights_by_type_and_occupation_file": "postfreeze/v9_typeweights.csv"}
    (HERE / "v9_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
