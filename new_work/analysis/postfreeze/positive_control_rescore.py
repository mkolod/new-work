"""Paper 2, positive-control re-scoring (docs/decisions.md, 2026-11-12, P8-1). No recoding: the author's existing codes
(pc_codes.csv) are compared with the verified labels (positive_controls_verified.yaml). Index absence of every control is
checked against the September 2016 and December 2019 editions with the corrected matcher. Reports agreement with the
packet's intended labels and sensitivity on the verified-new subsets (strict: term and duties new after Dec 2019;
broad: term new after Dec 2019, excluding weak-evidence items as a further variant), exact Clopper-Pearson 95% intervals.
Writes positive_control_rescore.json.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/positive_control_rescore.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from scipy import stats

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent
CODES = Path.home() / "ai-labor-papers" / "p2_title_audit" / "positive_controls" / "pc_codes.csv"
KEY = Path("data/interim/p2/title_audit/pc_key.parquet")


def cp(k: int, n: int) -> list:
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def main() -> None:
    ver = pd.DataFrame(yaml.safe_load((HERE / "positive_controls_verified.yaml").read_text()))
    ver["duties_new"] = ver.duties_new.map(lambda v: {True: "yes", False: "no"}.get(v, v))
    idx = {e: T.TitleIndex(A._index_on_units(e)) for e in ("2016", "2019")}
    ver["in_index_2016"] = [not T.is_new_title(T.normalise_title(w), idx["2016"], "exact") for w in ver.write_in]
    ver["in_index_2019"] = [not T.is_new_title(T.normalise_title(w), idx["2019"], "exact") for w in ver.write_in]
    key = pd.read_parquet(KEY)
    codes = pd.read_csv(CODES, dtype={"item": str}).drop_duplicates("item", keep="last")
    codes["item"] = codes.item.str.zfill(2)
    pos = key[key.group == "positive"].merge(codes[["item", "category"]], on="item")
    d = ver.merge(pos[["write_in", "item", "category"]], on="write_in", how="left")
    d["evidence"] = d.get("evidence", pd.Series(index=d.index, dtype=object)).fillna("adequate")
    d["strict_new"] = (d.label == "new title") & (d.duties_new == "yes")
    d["broad_new"] = d.label == "new title"
    out = {"label": "post-freeze P8-1 (docs/decisions.md 2026-11-12); drafting assistant's verification, not independent",
           "intended_agreement": {"k": int((d.category == "novel").sum()), "n": int(len(d)),
                                  "ci95": cp(int((d.category == "novel").sum()), len(d))},
           "labels": d.label.value_counts().to_dict(), "duties_new": d.duties_new.value_counts().to_dict(),
           "absent_2016": int((~d.in_index_2016).sum()), "absent_2019": int((~d.in_index_2019).sum())}
    for name, m in (("strict", d.strict_new), ("broad", d.broad_new), ("broad_adequate_evidence", d.broad_new & (d.evidence != "weak"))):
        k, n = int((d.category[m] == "novel").sum()), int(m.sum())
        out[f"sensitivity_{name}"] = {"k": k, "n": n, "ci95": cp(k, n), "items": d.write_in[m].tolist()}
    out["items"] = d[["item", "write_in", "label", "duties_new", "evidence", "in_index_2016", "in_index_2019", "category"]].to_dict(orient="records")
    (HERE / "positive_control_rescore.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=1))


if __name__ == "__main__":
    main()
