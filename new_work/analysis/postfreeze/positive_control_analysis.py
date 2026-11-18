"""Paper 2, positive-control audit analysis (specified in docs/decisions.md, 2026-11-12, before any coding).
Refuses until all 40 items are coded. Reads ~/ai-labor-papers/p2_title_audit/positive_controls/pc_codes.csv
(append-only; the last row of an item counts) and data/interim/p2/title_audit/pc_key.parquet; writes
positive_control.json (aggregates only): sensitivity (share of the 16 positive controls coded novel) and
false-positive rate (share of the 24 ordinary items coded novel), each with an exact Clopper-Pearson 95%
interval, and the code composition of each group. Reading fixed in advance: sensitivity below 0.5 means the
first audit's zero is uninformative about whether the coding can recognise novelty.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/positive_control_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
CODES = Path.home() / "ai-labor-papers" / "p2_title_audit" / "positive_controls" / "pc_codes.csv"
KEY = Path("data/interim/p2/title_audit/pc_key.parquet")
CATS = ["novel", "established", "spelling", "vague", "unclassifiable"]


def cp(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def main() -> None:
    key = pd.read_parquet(KEY)
    codes = pd.read_csv(CODES, dtype={"item": str}).drop_duplicates("item", keep="last")
    codes["item"] = codes.item.str.zfill(2)
    if set(codes.category.dropna()) - set(CATS):
        raise SystemExit(f"unknown categories: {set(codes.category) - set(CATS)}")
    d = key.merge(codes, on="item", how="left")
    if d.category.isna().any():
        raise SystemExit(f"{int(d.category.isna().sum())} of 40 items not yet coded; the analysis runs on all 40")
    out = {"label": "post-freeze positive-control audit (docs/decisions.md 2026-11-12); single coder (the author)"}
    for g in ("positive", "ordinary"):
        s = d[d.group == g]
        k, n = int((s.category == "novel").sum()), len(s)
        out[g] = {"n": n, "novel": k, "share_novel": k / n, "ci95": cp(k, n),
                  "composition": {c: int((s.category == c).sum()) for c in CATS}}
    out["sensitivity"] = out["positive"]["share_novel"]
    out["false_positive_rate"] = out["ordinary"]["share_novel"]
    out["reading"] = ("first audit's zero uninformative about recognising novelty" if out["sensitivity"] < 0.5
                      else "coding recognised most positive controls")
    (HERE / "positive_control.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
