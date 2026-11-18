"""Paper 2, V10-1 (docs/decisions.md 2026-11-16): reconcile the 28.3 -> 29.0 drops across counting units, and the
task-relevance record (Task Ratings, scale RT) of the 29 restorations last present in 28.3 and of the 25.3 case.
Writes reintro_reconcile.json and reintro_relevance.csv (Task IDs and values, no text).

Usage (repository root): PYTHONPATH=src taskset -c 6 python papers/p2_new_work/analysis/postfreeze/reintro_reconcile.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from ailabor.analysis import p2_layout as L
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent


def rk(r) -> tuple:
    return tuple(int(x) for x in str(r).split("."))


def ratings(release: str) -> pd.DataFrame:
    with zipfile.ZipFile(P._onet_zip(release)) as z:
        m = L._onet_member(z, "Task Ratings")
        d = L.onet_read(z, m)
    d = d[d["Scale ID"] == "RT"]
    return d.rename(columns={"O*NET-SOC Code": "occ", "Task ID": "task_id", "Data Value": "rt", "Date": "rt_date",
                             "N": "rt_n"})[["occ", "task_id", "rt", "rt_n", "rt_date"]]


def main() -> None:
    rel = dict(P.onet_statements())
    a, b = rel["28.3"], rel["29.0"]
    a = a.assign(task_id=a.task_id.astype(str)); b = b.assign(task_id=b.task_id.astype(str))
    da = a.groupby("occ").date.agg(lambda s: tuple(sorted(set(s.astype(str)))))
    db = b.groupby("occ").date.agg(lambda s: tuple(sorted(set(s.astype(str)))))
    unchanged = {o for o in da.index if o in db.index and da[o] == db[o]}
    pa, pb = set(zip(a.occ, a.text)), set(zip(b.occ, b.text))
    ia, ib = set(zip(a.occ, a.task_id)), set(zip(b.occ, b.task_id))
    g_text, g_id = pa - pb, ia - ib
    ids_a, ids_b = set(a.task_id), set(b.task_id)
    edited = a.merge(b, on=["occ", "task_id"], suffixes=("_a", "_b"))
    edited = edited[edited.text_a != edited.text_b]
    dup = int(a.duplicated(["occ", "text"]).sum())
    def split(s):
        return {"all": len(s), "in_unchanged_occupations": len({x for x in s if x[0] in unchanged}),
                "occupations": len({x[0] for x in s}), "unchanged_occupations": len({x[0] for x in s if x[0] in unchanged})}
    out = {"label": "post-freeze V10-1 (docs/decisions.md 2026-11-16), diagnostic",
           "occ_text_pairs_dropped": split(g_text), "occ_taskid_pairs_dropped": split(g_id),
           "distinct_task_ids_dropped_anywhere": len(ids_a - ids_b),
           "task_ids_kept_with_edited_text": int(len(edited)),
           "edited_text_in_unchanged_occupations": int(edited.occ.isin(unchanged).sum()),
           "duplicate_text_within_occupation_28_3": dup,
           "official": {"statements": 466, "additional_occupations": 228, "updated_occupations": 80},
           "occupations_dates_changed": len([o for o in da.index if o in db.index and da[o] != db[o]])}
    # relevance of the restorations
    rl = pd.read_csv(HERE / "reintro_ledger.csv", dtype=str)
    cache = {}
    def R(r):
        if r not in cache:
            cache[r] = ratings(r)
        return cache[r]
    rows = []
    for x in rl.itertuples():
        last, ret = x.match_last_release, x.release
        nxt = [k for k in sorted(rel, key=rk) if rk(k) > rk(last)][0]
        def get(r):
            d = R(r); m = d[(d.occ == x.occ) & (d.task_id == x.task_id_new)]
            return (float(m.rt.iloc[0]), m.rt_n.iloc[0], m.rt_date.iloc[0]) if len(m) else (None, None, None)
        o, on, odt = get(last)
        n, nn, ndt = get(ret)
        nx = get(nxt)[0]
        rows.append({"task_id": x.task_id_new, "occ": x.occ, "last_release": last, "drop_release": nxt,
                     "return_release": ret, "rt_last": o, "rt_n_last": on, "rt_date_last": odt,
                     "rt_row_in_drop_release": nx is not None, "rt_return": n, "rt_n_return": nn, "rt_date_return": ndt})
    r = pd.DataFrame(rows)
    r.to_csv(HERE / "reintro_relevance.csv", index=False)
    r29 = r[r.last_release == "28.3"]
    sup = r29[(r29.rt_last < 25) & (r29.rt_return >= 25) & (~r29.rt_row_in_drop_release)]
    out["restorations_28_3"] = {"n": int(len(r29)), "rt_last_below_25": int((r29.rt_last < 25).sum()),
                                "rt_last_10_to_25": int(((r29.rt_last >= 10) & (r29.rt_last < 25)).sum()),
                                "rt_last_missing": int(r29.rt_last.isna().sum()),
                                "rt_return_at_least_25": int((r29.rt_return >= 25).sum()),
                                "rt_return_missing": int(r29.rt_return.isna().sum()),
                                "supports_threshold_attribution": int(len(sup)),
                                "rt_last_range": [float(r29.rt_last.min()), float(r29.rt_last.max())],
                                "rt_return_range": [float(r29.rt_return.min()), float(r29.rt_return.max())],
                                "rt_dates_last": r29.rt_date_last.value_counts().to_dict(),
                                "rt_dates_return": r29.rt_date_return.value_counts().to_dict()}
    out["case_25_3"] = r[r.last_release != "28.3"].to_dict("records")
    # by Task ID (not exact text): the last release before the return in which the ID is listed for the occupation
    order = sorted(rel, key=rk)
    byid = []
    for x in rl.itertuples():
        pres = [k for k in order if rk(k) < rk(x.release) and ((rel[k].occ == x.occ) & (rel[k].task_id.astype(str) == x.task_id_new)).any()]
        last_id = max(pres, key=rk)
        d = R(last_id); m = d[(d.occ == x.occ) & (d.task_id == x.task_id_new)]
        byid.append({"task_id": x.task_id_new, "last_release_by_id": last_id, "rt_at_last_by_id": float(m.rt.iloc[0]) if len(m) else None})
    bi = pd.DataFrame(byid)
    out["by_task_id"] = {"last_release": bi.last_release_by_id.value_counts().to_dict(),
                         "rt_below_25_at_last": int((bi.rt_at_last_by_id < 25).sum()),
                         "case_3751": bi[bi.task_id == "3751"].to_dict("records")}
    r = r.merge(bi, on="task_id")
    r.to_csv(HERE / "reintro_relevance.csv", index=False)
    (HERE / "reintro_reconcile.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
