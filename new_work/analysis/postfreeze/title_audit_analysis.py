"""Paper 2, post-freeze title audit analysis (specified in docs/decisions.md, 2026-11-11, before any code
was seen). Runs only when all 300 items have a code. Inputs:
  ~/ai-labor-papers/p2_title_audit/author_codes.csv   item,category,unsure,coded_at (append-only; the last
                                                      row of an item counts, earlier rows are kept)
  data/interim/p2/title_audit/key.parquet, plan.json  strata and stratum populations (never shown)
Writes papers/p2_new_work/analysis/postfreeze/title_audit.json (aggregates only; no write-in text).

Estimates (stratified, weights N_h / n_h, variance with finite-population correction, normal 95% intervals):
 1. composition of UNMATCHED responses by year and pooled: share of each category; s = share novel;
    s_plus = novel + established;
 2. share novel among MATCHED responses (false matches), by year and pooled;
 3. novel share among unmatched by stratum (T1, T2, T3, software) and year; its change 2019 -> 2024 per
    stratum; the tercile gradient (scores T1 = -1, T2 = 0, T3 = +1, unweighted across the three terciles)
    and its change 2019 -> 2024 (descriptive, no labels);
 4. the implied genuine gradient change beta_g = (beta_obs - (1 - s) gamma) / s for the deviation-3
    estimate and its 90% interval, at the pooled s and its 95% interval ends, gamma in {-0.02, 0, +0.02};
 5. sensitivity: 1 and 4 with items marked unsure left out.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/title_audit_analysis.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CODES = Path.home() / "ai-labor-papers" / "p2_title_audit" / "author_codes.csv"
KEY = Path("data/interim/p2/title_audit")
CATS = ["novel", "established", "spelling", "vague", "unclassifiable"]


def strat_share(d: pd.DataFrame, pop: dict, ind: pd.Series) -> dict:
    """Stratified mean of indicator `ind` over the strata present in d (stratum = year, stratum, status)."""
    num, var, N = 0.0, 0.0, 0.0
    for h, g in d.groupby(["year", "stratum", "unmatched"]):
        Nh = pop[h]
        nh = len(g)
        p = ind.loc[g.index].mean()
        N += Nh
        num += Nh * p
        if nh > 1:
            var += Nh ** 2 * p * (1 - p) / (nh - 1) * (1 - nh / Nh)
    est = num / N
    se = math.sqrt(var) / N
    return {"est": est, "se": se, "ci95": (est - 1.96 * se, est + 1.96 * se), "n": int(len(d))}


def analyse(d: pd.DataFrame, pop: dict, beta: dict) -> dict:
    out = {}
    un, ma = d[d.unmatched], d[~d.unmatched]
    for lab, sub in (("2019", un[un.year == 2019]), ("2024", un[un.year == 2024]), ("pooled", un)):
        out[f"unmatched_{lab}"] = {c: strat_share(sub, pop, sub.category == c) for c in CATS}
        out[f"unmatched_{lab}"]["s_plus"] = strat_share(sub, pop, sub.category.isin(["novel", "established"]))
    for lab, sub in (("2019", ma[ma.year == 2019]), ("2024", ma[ma.year == 2024]), ("pooled", ma)):
        out[f"matched_novel_{lab}"] = strat_share(sub, pop, sub.category == "novel")
    by = {}
    for (y, s), g in un.groupby(["year", "stratum"]):
        by[f"{y}_{s}"] = strat_share(g, pop, g.category == "novel")
    out["novel_by_stratum"] = by
    ch = {s: by[f"2024_{s}"]["est"] - by[f"2019_{s}"]["est"] for s in ("T1", "T2", "T3", "software")}
    out["novel_change_by_stratum"] = ch
    grad = {y: (by[f"{y}_T3"]["est"] - by[f"{y}_T1"]["est"]) / 2 for y in (2019, 2024)}
    out["tercile_gradient"] = {"2019": grad[2019], "2024": grad[2024], "change": grad[2024] - grad[2019]}
    s = out["unmatched_pooled"]["novel"]
    rows = []
    for sv in (s["est"], max(s["ci95"][0], 1e-6), s["ci95"][1]):
        for g in (-0.02, 0.0, 0.02):
            f = lambda x: (x - (1 - sv) * g) / sv
            rows.append({"s": sv, "gamma": g, "beta_g": f(beta["est"]), "lo90": f(beta["ci90"][0]),
                         "hi90": f(beta["ci90"][1])})
    out["implied_genuine_gradient"] = rows
    return out


def main() -> None:
    key = pd.read_parquet(KEY / "key.parquet")
    plan = json.loads((KEY / "plan.json").read_text())
    pop = {(c["year"], c["stratum"], c["unmatched"]): c["population"] for c in plan["cells"]}
    codes = pd.read_csv(CODES, dtype={"item": str}).drop_duplicates("item", keep="last")
    codes["item"] = codes.item.str.zfill(3)
    if set(codes.category) - set(CATS):
        raise SystemExit(f"unknown categories: {set(codes.category) - set(CATS)}")
    d = key.merge(codes, on="item", how="left")
    if d.category.isna().any():
        raise SystemExit(f"{int(d.category.isna().sum())} of 300 items not yet coded; the analysis runs on all 300")
    d["unsure"] = d.unsure.fillna(False).astype(str).str.lower().isin(["true", "1", "yes", "unsure"])
    D = yaml.safe_load(Path("papers/p2_new_work/analysis/findings_deviation3.yaml").read_text())
    beta = D["h1"]["fepois"]
    res = {"label": "post-freeze title audit (docs/decisions.md 2026-11-11); single coder (the author)",
           "items": int(len(d)), "unsure": int(d.unsure.sum()),
           "main": analyse(d, pop, beta), "without_unsure": analyse(d[~d.unsure], pop, beta)}
    (HERE / "title_audit.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote title_audit.json")


if __name__ == "__main__":
    main()
