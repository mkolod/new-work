"""Paper 2: the author's blinded rating subsample (preregistration section 4.4; deviation 4,
docs/decisions.md 2026-11-10): all 59 H2 new tasks, 16 of the 32 new robustness-6 tasks and 75 of
the 118 H2 comparators, drawn with SEED and shuffled together. The page shows occupation and task
text only; the key (set, item, new or not) stays in data/interim/p2/author/.

Run: PYTHONPATH=src python papers/p2_new_work/analysis/rater/author_subsample.py sample | page
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ailabor.analysis import p2_analysis as A
from ailabor.utils import io

OUT = A.INTERIM / "author"
TEMPLATE = io.ROOT / "papers" / "p3_worker_race" / "analysis" / "validation" / "rating.template.html"


def draw() -> pd.DataFrame:
    rng = np.random.default_rng(A.SEED)
    sets = {}
    for name in ("h2", "r6"):
        key = pd.read_parquet(A.INTERIM / f"{name}_items_key.parquet")
        blind = pd.read_parquet(A.INTERIM / f"{name}_items_blind.parquet")
        sets[name] = key[["item", "is_new"]].merge(blind, on="item").assign(set=name)
    h2, r6 = sets["h2"], sets["r6"]
    new_h2 = h2[h2.is_new == 1]
    r6_new = r6[r6.is_new == 1].sort_values("item")
    new_r6 = r6_new.iloc[np.sort(rng.choice(len(r6_new), 16, replace=False))]
    comp = h2[h2.is_new == 0].sort_values("item")
    old = comp.iloc[np.sort(rng.choice(len(comp), 75, replace=False))]
    s = pd.concat([new_h2, new_r6, old], ignore_index=True)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["source_item"] = s["item"]
    s["item"] = [f"a{i:03d}" for i in range(len(s))]
    return s


def main(cmd: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "sample":
        s = draw()
        s.to_parquet(OUT / "key.parquet")
        items = s[["item", "occ_title", "text"]].rename(columns={"occ_title": "occupation",
                                                                 "text": "task"})
        (OUT / "items.json").write_text(json.dumps(items.to_dict("records"), indent=1) + "\n")
        print(len(s), s.groupby(["set", "is_new"]).size().to_dict())
    elif cmd == "page":
        html = TEMPLATE.read_text()
        html = html.replace("Paper 3 validation subsample: 150 O*NET tasks from 75 occupations.",
                            "Paper 2 author subsample: 150 O*NET tasks, in random order.")
        html = html.replace('"p3-ratings"', '"p2-author-ratings"')
        html = html.replace("__ITEMS__", (OUT / "items.json").read_text())
        html = html.replace("<title>Exposure Rating</title>", "<title>Paper 2 Exposure Rating</title>")
        (OUT / "exposure_rating.html").write_text(html)
        print(OUT / "exposure_rating.html")


if __name__ == "__main__":
    main(sys.argv[1])
