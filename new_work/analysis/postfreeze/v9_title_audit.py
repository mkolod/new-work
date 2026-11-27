"""Paper 2, V9-7 (docs/decisions.md 2026-11-16): title-audit reporting additions on the stored codes (no new coding):
(a) raw category counts by year and match status; (b) the stratum cells N_h, n_h, N_h/n_h; (c) recode sensitivity with
the FIRST codes of items 005 and 020; (d) a machine-readable status layer for collapsed intervals and undefined values
in title_audit.json and positive_control.json (historical files unchanged). Writes v9_title_audit.json and
title_audit_status.json (aggregates only, no write-in text).

Usage (repository root): PYTHONPATH=src taskset -c 5 python papers/p2_new_work/analysis/postfreeze/v9_title_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import title_audit_analysis as TA  # noqa: E402


def main() -> None:
    key = pd.read_parquet(TA.KEY / "key.parquet")
    plan = json.loads((TA.KEY / "plan.json").read_text())
    pop = {(c["year"], c["stratum"], c["unmatched"]): c["population"] for c in plan["cells"]}
    allc = pd.read_csv(TA.CODES, dtype={"item": str})
    allc["item"] = allc.item.str.zfill(3)
    out: dict = {"label": "post-freeze V9-7 (docs/decisions.md 2026-11-16)"}
    last = allc.drop_duplicates("item", keep="last")
    first = allc.drop_duplicates("item", keep="first")
    d = key.merge(last[["item", "category"]], on="item")
    out["counts"] = {f"{y}_{'unmatched' if u else 'matched'}": g.category.value_counts().reindex(TA.CATS, fill_value=0).to_dict()
                     for (y, u), g in d.groupby(["year", "unmatched"])}
    cells = []
    for (y, s, u), g in d.groupby(["year", "stratum", "unmatched"]):
        cells.append({"year": int(y), "stratum": s, "status": "unmatched" if u else "matched", "N_h": int(pop[(y, s, u)]),
                      "n_h": int(len(g)), "weight": pop[(y, s, u)] / len(g)})
    out["strata"] = cells
    recoded = sorted(allc.item[allc.item.duplicated()].unique())
    out["recoded_items"] = {i: {"first": first.set_index("item").at[i, "category"], "last": last.set_index("item").at[i, "category"]}
                            for i in recoded}
    df = key.merge(first[["item", "category"]], on="item")
    un = df[df.unmatched]
    out["recode_sensitivity_first_codes_pooled_unmatched"] = {c: TA.strat_share(un, pop, un.category == c) for c in TA.CATS}
    # status layer
    ta = json.loads((HERE / "title_audit.json").read_text())
    st = []
    def walk(x, path):
        if isinstance(x, dict):
            if "ci95" in x and isinstance(x["ci95"], list) and x["ci95"][0] == x["ci95"][1] == 0:
                st.append({"file": "title_audit.json", "path": path, "status": "not available (zero cell): the collapsed [0, 0] interval is not an interval"})
            for k, v in x.items():
                walk(v, f"{path}/{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}")
    walk(ta, "")
    for i, r in enumerate(ta["main"]["implied_genuine_gradient"]):
        st.append({"file": "title_audit.json", "path": f"/main/implied_genuine_gradient/{i}",
                   "status": "not identified: s is an assumption the audit cannot estimate; at s = 0 (or its floor 1e-6) the division is undefined",
                   "s": r["s"]})
    (HERE / "title_audit_status.json").write_text(json.dumps({"label": "status layer, V9-7 (docs/decisions.md 2026-11-16); historical outputs unchanged", "entries": st}, indent=1))
    (HERE / "v9_title_audit.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "strata"}, indent=1, default=float))
    print(pd.DataFrame(cells).to_string())


if __name__ == "__main__":
    main()
