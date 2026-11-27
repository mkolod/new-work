"""Paper 2, post-freeze task checks (docs/decisions.md, 2026-11-12): (a) the selection funnel; (b) the
semantic-novelty audit of the 59 new tasks against all earlier O*NET releases (same occupation: re-added;
other occupations: recorded elsewhere earlier), token_set_ratio and TF-IDF cosine with pre-set classes; and
the E0/E1/E2 label composition of new tasks and comparators (descriptive). Writes task_checks.json and
h2_semantic_novelty.csv (O*NET text, CC BY 4.0). Prints counts only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/task_checks.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process
from sklearn.feature_extraction.text import TfidfVectorizer

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_secondary as sec

HERE = Path(__file__).resolve().parent
INT = Path("data/interim/p2")


def rel_key(r) -> tuple:
    return tuple(int(x) for x in str(r).split("."))


def stage(d: pd.DataFrame) -> dict:
    return {"statements": int(len(d)), "occupations": int(d.occ.nunique()),
            "date_min": str(d.date.min()), "date_max": str(d.date.max())}


def classify(tsr: float, cos: float) -> str:
    if tsr >= 80 or cos >= 0.6:
        return "near-duplicate"
    if tsr >= 60 or cos >= 0.4:
        return "related"
    return "no close earlier statement"


def main() -> None:
    c = A.cfg()
    ups = pd.read_parquet(INT / "updates.parquet")
    _, h2occ = sec.validation_half(sorted(P.onet_table(c["task_diff"]["last_release"]).occ.unique()),
                                   c["rater"]["validation_seed"])
    h2occ = set(h2occ)
    s0 = ups
    s1 = s0[s0.window == "post"]
    s2 = s1[s1.occ.isin(h2occ)]
    s3 = s2[s2.new]
    s4 = s3[s3.incumbent]
    stages = [("statements in update events, releases 20.1-31.0", s0), ("post window (dated 2023 or later)", s1),
              ("eligible (non-validation) occupations", s2), ("similarity below 80", s3), ("incumbent source", s4)]
    funnel = []
    prev = None
    for name, d in stages:
        rec = {"stage": name, **stage(d)}
        if prev is not None:
            rec["removed_statements"] = int(len(prev) - len(d))
            rec["removed_occupations"] = int(prev.occ.nunique() - d.occ.nunique())
        funnel.append(rec)
        prev = d
    # time since the occupation's previous update event (statement dates, months)
    ym = lambda s: pd.Period(str(s)[:7], "M")
    gaps = []
    for occ, g in s4.groupby("occ"):
        this = ym(g.date.iloc[0])
        earlier = ups[(ups.occ == occ) & (ups.date.map(lambda x: ym(x) < this))]
        gaps.append(float((this - ym(earlier.date.max())).n) if len(earlier) else np.nan)
    gaps = pd.Series(gaps)
    out = {"label": "post-freeze task checks (docs/decisions.md 2026-11-12)", "funnel": funnel,
           "months_since_previous_update": {"n_occ": int(gaps.notna().sum()), "no_earlier_update": int(gaps.isna().sum()),
                                            "median": float(gaps.median()), "p25": float(gaps.quantile(0.25)),
                                            "p75": float(gaps.quantile(0.75))}}
    # (b) semantic novelty against all earlier releases
    led = pd.read_csv(HERE / "h2_task_ledger.csv", comment="#", dtype={"task_id": str, "release": str, "prev_release": str})
    new = led[led.is_new == 1]
    rel = P.onet_statements()
    allst = pd.concat([d.assign(release=r)[["release", "occ", "task_id", "text"]] for r, d in rel], ignore_index=True)
    allst["task_id"] = allst.task_id.astype(str)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(pd.concat([allst.text, new.text]).astype(str))
    rows = []
    for r in new.itertuples():
        earlier = allst[allst.release.map(rel_key) <= rel_key(r.prev_release)]
        res = {"occ": r.occ, "task_id": r.task_id, "text": r.text}
        for scope, pool in (("same_occupation", earlier[earlier.occ == r.occ]),
                            ("other_occupations", earlier[(earlier.occ != r.occ)])):
            pool = pool.drop_duplicates("text")
            m = process.extractOne(r.text, pool.text.tolist(), scorer=fuzz.token_set_ratio, processor=default_process)
            cs = (vec.transform([r.text]) @ vec.transform(pool.text.tolist()).T).toarray()[0]
            j = int(np.argmax(cs))
            res[f"{scope}_tsr"] = float(m[1])
            res[f"{scope}_tsr_text"] = m[0]
            res[f"{scope}_cos"] = float(cs[j])
            res[f"{scope}_cos_text"] = pool.text.iloc[j]
            res[f"{scope}_class"] = classify(m[1], cs[j])
        rows.append(res)
    sn = pd.DataFrame(rows)
    hdr = ("# Paper 2 semantic-novelty audit (post-freeze, docs/decisions.md 2026-11-12). O*NET task text, National "
           "Center for O*NET Development, CC BY 4.0 (https://www.onetcenter.org/license_db.html); modified.\n")
    with open(HERE / "h2_semantic_novelty.csv", "w") as f:
        f.write(hdr)
        sn.to_csv(f, index=False)
    out["semantic"] = {s: sn[f"{s}_class"].value_counts().to_dict() for s in ("same_occupation", "other_occupations")}
    either = np.where((sn.same_occupation_class == "near-duplicate") | (sn.other_occupations_class == "near-duplicate"),
                      "near-duplicate", np.where((sn.same_occupation_class == "related") | (sn.other_occupations_class == "related"),
                                                 "related", "no close earlier statement"))
    out["semantic"]["either"] = pd.Series(either).value_counts().to_dict()
    # label composition
    comp = led.groupby("is_new").label_primary.value_counts().unstack(fill_value=0)
    out["label_composition"] = {("new" if k == 1 else "comparator"): {c: int(v) for c, v in row.items()}
                                for k, row in comp.iterrows()}
    (HERE / "task_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("funnel", "months_since_previous_update", "semantic", "label_composition")}, indent=1))


if __name__ == "__main__":
    main()
