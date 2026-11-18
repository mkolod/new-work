"""Paper 2, post-freeze item P6 (docs/decisions.md, 2026-11-11): a blinded, stratified 300-item packet
of ACS write-ins for the author to code later. Strata: year (2019, 2024) x match status under the
deviation-3 matcher (matched, unmatched) x stratum (exposure terciles T1-T3 of the H1 units excluding
the software group, and the software group). Per year: each tercile 30 unmatched + 12 matched; software
16 unmatched + 8 matched. Seed default_rng(20261112). The packet (item, write-in as written, Census
occupation title of its code) and the instructions go to ~/ai-labor-papers/p2_title_audit/; the key
(strata, unit, stratum population counts for weighting) to data/interim/p2/title_audit/. No write-in
text is printed; the script prints stratum counts only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/title_audit_packet.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T

OUT = Path.home() / "ai-labor-papers" / "p2_title_audit"
KEY = Path("data/interim/p2/title_audit")
PLAN = {"T1": (30, 12), "T2": (30, 12), "T3": (30, 12), "software": (16, 8)}   # (unmatched, matched)

INSTRUCTIONS = """# Paper 2 title audit: instructions

This packet holds 300 job titles that people wrote on the American Community Survey (2019 and 2024
public-use write-in samples), with the Census occupation title of the code each one was given. They
were drawn at random within hidden strata, and some of them were matched to the Census index while
others were not. You are not told which item is in which group. Please do not try to look anything up
in the analysis files.

For each item, give exactly one category:

- **novel**: plausibly a new kind of work, one that the Census index of job titles would not yet list
  (for example a new technology or a new kind of service).
- **established**: an established job title that simply is not in the index under this wording
  ("established but unindexed"). If the title is ordinary and you would expect the index to list it,
  use this category, even if you suspect it actually matched.
- **spelling**: a known title, but misspelled, abbreviated or truncated ("CUST SVC REP").
- **vague**: too general to tell what the work is ("MANAGER", "WORKER", "OWNER").
- **unclassifiable**: not a job title, or cannot be read.

Rules:
1. Judge the words as written, using the occupation title only as context.
2. When torn between two categories, choose the earlier one in this order: spelling, vague, established,
   novel, unclassifiable. Mark it unsure.
3. Take your time; there is no deadline. The paper's version 2 does not wait for this audit.

How to answer: in the chat, give the item number and the category, optionally followed by "unsure", for
example `017 vague` or `142 novel unsure`. Ten or twenty at a time is fine.

The file `packet.csv` has the same 300 items with an empty `category` column, if you prefer a
spreadsheet.
"""


def frame(year: int, lay: pd.DataFrame) -> pd.DataFrame:
    R, _ = P.reference_editions()
    wi = P.writeins(year).assign(code=lambda d: A._units(d.code, year))
    idx = T.TitleIndex(A._index_on_units(R[year]))
    d = wi.assign(norm=wi.title.map(T.normalise_title))
    d = d[d.title.map(T.valid_title) & (d.norm != "")]
    d["unmatched"] = [T.is_new_title(t, idx, "exact") for t in d.norm]
    d = d.merge(lay, left_on="code", right_on="occ", how="inner")
    d["year"] = year
    return d


def main() -> None:
    lay = P.h1_layout_real()
    lay = lay[lay.E.notna()][["occ", "E", "S"]]
    q = np.quantile(lay.E, [1 / 3, 2 / 3])
    lay["tercile"] = np.where(lay.E <= q[0], "T1", np.where(lay.E <= q[1], "T2", "T3"))
    lay["stratum"] = np.where(lay.S == 1, "software", lay.tercile)
    rng = np.random.default_rng(20261112)
    picks, pops = [], []
    for y in (2019, 2024):
        d = frame(y, lay)
        for s, (nu, nm) in PLAN.items():
            for status, n in ((True, nu), (False, nm)):
                cell = d[(d.stratum == s) & (d.unmatched == status)]
                pops.append({"year": y, "stratum": s, "unmatched": status, "population": int(len(cell)),
                             "drawn": int(min(n, len(cell)))})
                take = cell.iloc[rng.choice(len(cell), size=min(n, len(cell)), replace=False)]
                picks.append(take.assign(cell_population=len(cell)))
    s = pd.concat(picks, ignore_index=True)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["item"] = [f"{i + 1:03d}" for i in range(len(s))]
    ptitle = P.pums_members().drop_duplicates("pums").set_index("pums").title
    s["occupation"] = s.code.map(ptitle)
    OUT.mkdir(parents=True, exist_ok=True)
    KEY.mkdir(parents=True, exist_ok=True)
    s[["item", "year", "stratum", "unmatched", "code", "norm", "cell_population"]].to_parquet(KEY / "key.parquet")
    (KEY / "plan.json").write_text(json.dumps({"seed": 20261112, "plan": PLAN, "cells": pops}, indent=1))
    pk = s[["item", "title", "occupation"]].rename(columns={"title": "write_in"})
    pk.assign(category="", unsure="").to_csv(OUT / "packet.csv", index=False)
    with open(OUT / "packet.md", "w") as f:
        f.write("# Paper 2 title audit packet (300 items)\n\nSee INSTRUCTIONS.md. Item: write-in "
                "(Census occupation of its code).\n\n")
        for r in pk.itertuples():
            f.write(f"- **{r.item}**: {r.write_in}  ({r.occupation})\n")
    (OUT / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)
    print(json.dumps(pops, indent=0))
    print("items", len(s), "-> packet in", OUT, "; key in", KEY)


if __name__ == "__main__":
    main()
