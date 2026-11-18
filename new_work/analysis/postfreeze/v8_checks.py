"""Paper 2, v8 post-freeze checks (docs/decisions.md, 2026-11-12: P8-2, P8-3, P8-4, P8-6). Light CPU, no new ratings.
P8-2 comparator audit and type-standardised theta; P8-3 theta under the stored rerun labels, paired model-minus-author
errors, author x rater cross-tab; P8-4 PPML attrition flow; P8-6 dated nearest earlier statements for the 59 new tasks
(same specification as task_checks.py, adding release and date), overlap count, and retained versus held-out composition.
Writes v8_checks.json, comparator_pairs.csv and h2_novelty_dated.csv (O*NET text, CC BY 4.0). Prints aggregates only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/v8_checks.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process
from sklearn.feature_extraction.text import TfidfVectorizer

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_secondary as sec
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent
INT = Path("data/interim/p2")
SC = {"E0": 0.0, "E1": 1.0, "E2": 0.5, "E3": 0.5}
CC = "CC BY 4.0 (https://www.onetcenter.org/license_db.html)"


def rk(r) -> tuple:
    return tuple(int(x) for x in str(r).split("."))


def theta(df: pd.DataFrame, w: str | None = None) -> dict:
    m = pf.feols("score ~ is_new | occ", data=df, weights=w, vcov={"CRV3": "occ"})
    t = m.tidy().loc["is_new"]
    G = df.occ.nunique()
    from scipy import stats
    q = stats.t.ppf(0.95, G - 1)
    return {"est": float(t["Estimate"]), "se": float(t["Std. Error"]), "ci90": [float(t["Estimate"] - q * t["Std. Error"]),
            float(t["Estimate"] + q * t["Std. Error"])], "N": int(len(df)), "G": int(G)}


def main() -> None:
    out: dict = {"label": "post-freeze v8 checks (docs/decisions.md 2026-11-12)"}
    key = pd.read_parquet(INT / "h2_items_key.parquet")
    prim = pd.read_parquet(INT / "ratings/h2_exposure_primary.parquet")
    items = key.merge(prim[["item", "score"]], on="item")
    rel = dict(P.onet_statements())
    # ---- P8-2 comparator audit --------------------------------------------------------------------------------------
    rows = []
    for (occ, r0), g in key.groupby(["occ", "prev_release"]):
        pool = rel[str(r0)][rel[str(r0)].occ == occ]
        new, comp = g[g.is_new == 1], g[g.is_new == 0]
        rows.append({"occ": occ, "prev_release": str(r0), "release": str(new.release.iloc[0]),
                     "new_core": int((new.task_type == "Core").sum()), "new_supp": int((new.task_type == "Supplemental").sum()),
                     "pool_core": int((pool.task_type == "Core").sum()), "pool_supp": int((pool.task_type == "Supplemental").sum()),
                     "comp_core": int((comp.task_type == "Core").sum()), "comp_supp": int((comp.task_type == "Supplemental").sum()),
                     "comp_repeat_rows": int(comp.duplicated("task_id").sum()), "pool_size": int(len(pool))})
    pr = pd.DataFrame(rows)
    pr.to_csv(HERE / "comparator_pairs.csv", index=False)
    # matched types per pair
    nn = key[key.is_new == 1].set_index("task_id").task_type
    cmp = key[key.is_new == 0].assign(new_type=lambda d: d.pair_id.map(nn))
    out["comparators"] = {
        "rule": "per update, 2 per new task allocated across types in proportion to the previous release (largest remainder); not matched to the new task's type",
        "totals": {"new_core": int(pr.new_core.sum()), "new_supp": int(pr.new_supp.sum()), "comp_core": int(pr.comp_core.sum()),
                   "comp_supp": int(pr.comp_supp.sum()), "pool_core": int(pr.pool_core.sum()), "pool_supp": int(pr.pool_supp.sum())},
        "expected_comp_core_under_rule": float((2 * (pr.new_core + pr.new_supp) * pr.pool_core / pr.pool_size).sum()),
        "pairs_type_matched": int((cmp.task_type == cmp.new_type).sum()), "pairs": int(len(cmp)),
        "repeat_rows": int(pr.comp_repeat_rows.sum()), "updates": int(len(pr)),
        "updates_with_draw_beyond_pool": int(((pr.comp_core > pr.pool_core) | (pr.comp_supp > pr.pool_supp)).sum())}
    core = items[items.task_type.astype(str).str.strip() == "Core"]
    s = T.h2_sample(core[core.is_new == 1], core[core.is_new == 0], primary=True)
    out["core_only"] = {"N": int(len(s)), "new": int((s.is_new == 1).sum()), "comp": int((s.is_new == 0).sum()), "G": int(s.occ.nunique())}
    # type-standardised theta
    d = items.copy()
    w = np.ones(len(d))
    kept_unadjusted = 0
    for occ, g in d.groupby("occ"):
        nmix = g[g.is_new == 1].task_type.value_counts(normalize=True)
        cmix = g[g.is_new == 0].task_type.value_counts(normalize=True)
        if not set(nmix.index) <= set(cmix.index):
            kept_unadjusted += 1
            continue
        for i in g.index[g.is_new == 0]:
            t = g.at[i, "task_type"]
            w[d.index.get_loc(i)] = nmix.get(t, 0.0) / cmix[t]
    d["w"] = w
    out["theta_primary_check"] = theta(d)
    out["theta_type_standardised"] = {**theta(d[d.w > 0], "w"), "occupations_unadjusted": kept_unadjusted}
    # ---- P8-3 rater diagnostics -------------------------------------------------------------------------------------
    det = pd.read_parquet(INT / "ratings/h2_exposure_primary_raw_determinism.parquet")
    p2 = det[det["pass"] == 2].set_index("item_id").label.map(SC)
    d2 = items.assign(score=items.item.map(p2).fillna(items.score))
    out["theta_rerun_labels"] = {**theta(d2), "items_with_rerun_label": int(items.item.isin(p2.index).sum()),
                                 "labels_changed": int((items.item.map(p2) != items.score).sum())}
    ak = pd.read_parquet(INT / "author/key.parquet")
    ar = json.loads((INT / "author/ratings_author.json").read_text())
    ak["author"] = ak["item"].map(lambda k: SC.get(ar[k]["label"]) if k in ar else np.nan)
    h2a = ak[ak["set"] == "h2"].merge(items[["item", "score", "occ"]], left_on="source_item", right_on="item", suffixes=("", "_m"))
    h2a["err"] = h2a.score - h2a.author
    pe = {}
    for lab, gg in h2a.groupby("is_new"):
        pe["new" if lab == 1 else "comparator"] = {"n": int(len(gg)), "mean_model_minus_author": float(gg.err.mean()),
                                                   "se": float(gg.err.std(ddof=1) / np.sqrt(len(gg)))}
    pe["difference_new_minus_comparator"] = pe["new"]["mean_model_minus_author"] - pe["comparator"]["mean_model_minus_author"]
    out["paired_errors_vs_author"] = pe
    out["author_rater_crosstab"] = json.loads((HERE.parent / "rater/author_agreement.json").read_text())["crosstab_author_rows_qwen_cols"]
    # ---- P8-4 PPML attrition ------------------------------------------------------------------------------------------
    lay = P.h1_layout_real()
    R, _ = P.reference_editions()
    t = {}
    for y in (2019, 2024):
        wi = P.writeins(y).assign(code=lambda dd, y=y: A._units(dd.code, y))
        t[y] = T.count_new_titles(wi, T.TitleIndex(A._index_on_units(R[y])), "exact")
    wd = A.wide(t[2019], t[2024], lay)
    both = (wd.n0 > 0) & (wd.n1 > 0)
    out["ppml_flow"] = {"units_with_exposure": int(len(wd)), "write_ins_in_both_years": int(both.sum()),
                        "missing_a_year": int((~both).sum()),
                        "with_unmatched_response": int((both & ((wd.k0 + wd.k1) > 0)).sum()),
                        "all_zero_unmatched": int((both & ((wd.k0 + wd.k1) == 0)).sum())}
    # ---- P8-6 dated nearest earlier statements and held-out composition ------------------------------------------------
    allst = pd.concat([dd.assign(release=r)[["release", "occ", "task_id", "text", "date"]] for r, dd in rel.items()], ignore_index=True)
    led = pd.read_csv(HERE / "h2_task_ledger.csv", comment="#", dtype={"task_id": str, "release": str, "prev_release": str})
    newt = led[led.is_new == 1]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(pd.concat([allst.text, newt.text]).astype(str))
    recs = []
    for r in newt.itertuples():
        earlier = allst[allst.release.map(rk) <= rk(r.prev_release)]
        rec = {"occ": r.occ, "task_id": r.task_id, "release": r.release, "date": r.date, "text": r.text}
        for scope, pool in (("same", earlier[earlier.occ == r.occ]), ("other", earlier[earlier.occ != r.occ])):
            pool = pool.drop_duplicates("text").reset_index(drop=True)
            m = process.extractOne(r.text, pool.text.tolist(), scorer=fuzz.token_set_ratio, processor=default_process)
            cs = (vec.transform([r.text]) @ vec.transform(pool.text.tolist()).T).toarray()[0]
            j = int(np.argmax(cs))
            tsr_i = m[2]
            cls = "near-duplicate" if (m[1] >= 80 or cs[j] >= 0.6) else ("related" if (m[1] >= 60 or cs[j] >= 0.4) else "none")
            best = tsr_i if m[1] >= 80 or not cs[j] >= 0.6 else j
            rec.update({f"{scope}_class": cls, f"{scope}_tsr": float(m[1]), f"{scope}_cos": float(cs[j]),
                        f"{scope}_match_text": pool.text[best], f"{scope}_match_release": pool.release[best],
                        f"{scope}_match_date": str(pool.date[best]), f"{scope}_match_occ": pool.occ[best]})
        recs.append(rec)
    nd = pd.DataFrame(recs)
    with open(HERE / "h2_novelty_dated.csv", "w") as f:
        f.write(f"# Paper 2 dated novelty audit (post-freeze, docs/decisions.md 2026-11-12). O*NET task text, {CC}; modified.\n")
        nd.to_csv(f, index=False)
    out["novelty"] = {"same": nd.same_class.value_counts().to_dict(), "other": nd.other_class.value_counts().to_dict(),
                      "near_dup_both": int(((nd.same_class == "near-duplicate") & (nd.other_class == "near-duplicate")).sum()),
                      "same_near_dup_match_releases": nd[nd.same_class == "near-duplicate"].same_match_release.value_counts().to_dict()}
    ups = pd.read_parquet(INT / "updates.parquet")
    c = A.cfg()
    _, h2occ = sec.validation_half(sorted(P.onet_table(c["task_diff"]["last_release"]).occ.unique()), c["rater"]["validation_seed"])
    post = ups[ups.window == "post"].assign(half=lambda x: np.where(x.occ.isin(set(h2occ)), "retained", "held_out"))
    comp = {}
    for h, g in post.groupby("half"):
        comp[h] = {"statements": int(len(g)), "occupations": int(g.occ.nunique()),
                   "core_share": float((g.task_type == "Core").mean()), "incumbent_share": float(g.incumbent.mean()),
                   "new_by_similarity_share": float(g.new.mean()), "major_groups": int(g.occ.str[:2].nunique())}
    out["held_out_composition"] = comp
    (HERE / "v8_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("author_rater_crosstab",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
