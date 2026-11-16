"""Paper 2, V10-5 (docs/decisions.md 2026-11-16): three prior-record flags for the 59 new tasks over releases 20.1 to
the previous release: same 2019 occupation (25.1+), predecessor occupation (2010 codes crosswalked to it, 20.1-25.0),
anywhere; by the v8 near-duplicate rule and by exact Task ID. Writes prior_flags.json and prior_flags.csv (IDs, flags).

Usage (repository root): PYTHONPATH=src taskset -c 6 python papers/p2_new_work/analysis/postfreeze/prior_flags.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process
from sklearn.feature_extraction.text import TfidfVectorizer

from ailabor.analysis import p2_layout as L
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent


def rk(r) -> tuple:
    return tuple(int(x) for x in str(r).split("."))


def raw_table(r: str) -> pd.DataFrame:
    """A release's Task Statements with its own (unmapped) occupation codes."""
    with zipfile.ZipFile(P._onet_zip(r)) as z:
        d = L.onet_read(z, L._onet_member(z, "Task Statements"), usecols=["O*NET-SOC Code", "Task ID", "Task"])
    return d.rename(columns={"O*NET-SOC Code": "occ", "Task ID": "task_id", "Task": "text"}).assign(release=r)


def main() -> None:
    order = P.onet_releases()
    xw = P.onet_taxonomy_crosswalk()
    st = pd.concat([raw_table(r) for r in order if rk(r) <= rk("31.0")], ignore_index=True)
    led = pd.read_csv(HERE / "h2_task_ledger.csv", comment="#", dtype=str)
    new = led[led.is_new == "1"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(pd.concat([st.text, new.text]).astype(str))
    rows = []
    for r in new.itertuples():
        earlier = st[st.release.map(rk) <= rk(r.prev_release)]
        pred = set(xw[xw.soc2019 == r.occ].soc2010)
        scopes = {"same_2019": earlier[(earlier.occ == r.occ) & (earlier.release.map(rk) >= (25, 1))],
                  "predecessor_2010": earlier[earlier.occ.isin(pred) & (earlier.release.map(rk) < (25, 1))],
                  "anywhere": earlier}
        rec = {"task_id": r.task_id, "occ": r.occ}
        for k, pool in scopes.items():
            rec[f"{k}_id"] = bool((pool.task_id.astype(str) == r.task_id).any())
            pl = pool.drop_duplicates("text").text.astype(str).tolist()
            if not pl:
                rec[f"{k}_neardup"] = False
                continue
            m = process.extractOne(r.text, pl, scorer=fuzz.token_set_ratio, processor=default_process)
            cs = (vec.transform([r.text]) @ vec.transform(pl).T).toarray()[0].max()
            rec[f"{k}_neardup"] = bool(m[1] >= 80 or cs >= 0.6)
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "prior_flags.csv", index=False)
    out = {"label": "post-freeze V10-5 (docs/decisions.md 2026-11-16), counts only; releases 20.1-31.0",
           "counts": {c: int(d[c].sum()) for c in d.columns if c != "task_id" and c.endswith(("_id", "_neardup"))},
           "same_or_predecessor_neardup": int((d.same_2019_neardup | d.predecessor_2010_neardup).sum()),
           "same_or_predecessor_id": int((d.same_2019_id | d.predecessor_2010_id).sum()), "n": int(len(d))}
    (HERE / "prior_flags.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
