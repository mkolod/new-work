"""Paper 2, P8-6 companion (docs/decisions.md, 2026-11-12): for each same-occupation near-duplicate of a new task, the last
earlier release in which the matched statement was present in that occupation and whether it was present in the release
immediately before the update. Writes reintro_releases.csv (no text). Usage: python .../reintro_releases.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent


def rk(r) -> tuple:
    return tuple(int(x) for x in str(r).split("."))


def main() -> None:
    nd = pd.read_csv(HERE / "h2_novelty_dated.csv", comment="#", dtype=str)
    led = pd.read_csv(HERE / "h2_task_ledger.csv", comment="#", dtype=str)
    prev = led[led.is_new == "1"].set_index("task_id").prev_release
    rel = dict(P.onet_statements())
    rows = []
    for r in nd[nd.same_class == "near-duplicate"].itertuples():
        pr = prev[r.task_id]
        rels = [k for k, d in rel.items() if rk(k) <= rk(pr) and ((d.occ == r.occ) & (d.text == r.same_match_text)).any()]
        rows.append({"task_id": r.task_id, "occ": r.occ, "release": r.release, "prev_release": pr,
                     "match_last_release": max(rels, key=rk) if rels else None,
                     "match_in_prev_release": bool(((rel[pr].occ == r.occ) & (rel[pr].text == r.same_match_text)).any())})
    pd.DataFrame(rows).to_csv(HERE / "reintro_releases.csv", index=False)
    print(pd.DataFrame(rows).groupby(["prev_release", "match_last_release", "match_in_prev_release"]).size())


if __name__ == "__main__":
    main()
