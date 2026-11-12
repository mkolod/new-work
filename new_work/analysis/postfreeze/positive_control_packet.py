"""Paper 2, positive-control audit packet (docs/decisions.md, 2026-11-12). 16 positive controls
(positive_controls.yaml, checked absent from the December 2019 index under the deviation-3 matcher) and 24
ordinary write-ins drawn from 2024 responses that matched that index, excluding the first audit's items;
shuffled with default_rng(20261113). Packet to ~/ai-labor-papers/p2_title_audit/positive_controls/, key to
data/interim/p2/title_audit/pc_key.parquet. Prints counts only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/positive_control_packet.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent
OUT = Path.home() / "ai-labor-papers" / "p2_title_audit" / "positive_controls"
KEY = Path("data/interim/p2/title_audit")

INSTRUCTIONS = """# Paper 2 title audit, second packet: instructions

This packet has 40 job titles. Code them exactly as in the first packet, one category per item:

- **novel**: plausibly a new kind of work that the Census index of job titles would not yet list.
- **established**: an established job title that is not in the index under this wording.
- **spelling**: a known title, misspelled, abbreviated or truncated.
- **vague**: too general to tell what the work is.
- **unclassifiable**: not a job title, or cannot be read.

When torn between two, choose the earlier in this order: spelling, vague, established, novel, unclassifiable,
and mark it unsure. Judge the words as written, with the occupation title as context. You are not told where
the items come from. Answer in the chat as `item category` (optionally `unsure`), e.g. `07 novel`.
"""


def main() -> None:
    pcs = yaml.safe_load((HERE / "positive_controls.yaml").read_text())
    R, _ = P.reference_editions()
    idx = T.TitleIndex(A._index_on_units(R[2024]))
    absent = [T.is_new_title(T.normalise_title(p["write_in"]), idx, "exact") for p in pcs]
    if not all(absent):
        bad = [p["write_in"] for p, a in zip(pcs, absent) if not a]
        raise SystemExit(f"positive controls present in the December 2019 index: {bad} (replace and log)")
    first = pd.read_parquet(KEY / "key.parquet")
    wi = P.writeins(2024).assign(code=lambda d: A._units(d.code, 2024))
    wi = wi.assign(norm=wi.title.map(T.normalise_title))
    wi = wi[wi.title.map(T.valid_title) & (wi.norm != "")]
    wi["unmatched"] = [T.is_new_title(t, idx, "exact") for t in wi.norm]
    pool = wi[~wi.unmatched & ~wi.norm.isin(set(first.norm))]
    rng = np.random.default_rng(20261113)
    ordi = pool.iloc[rng.choice(len(pool), 24, replace=False)]
    ptitle = P.pums_members().drop_duplicates("pums").set_index("pums").title
    rows = [{"write_in": p["write_in"], "occupation": p["occupation"], "group": "positive", "code": None}
            for p in pcs]
    rows += [{"write_in": r.title, "occupation": ptitle.get(r.code, ""), "group": "ordinary", "code": r.code}
             for r in ordi.itertuples()]
    d = pd.DataFrame(rows)
    d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
    d["item"] = [f"{i + 1:02d}" for i in range(len(d))]
    OUT.mkdir(parents=True, exist_ok=True)
    d[["item", "group", "code", "write_in"]].to_parquet(KEY / "pc_key.parquet")
    pk = d[["item", "write_in", "occupation"]]
    pk.assign(category="", unsure="").to_csv(OUT / "packet.csv", index=False)
    with open(OUT / "packet.md", "w") as f:
        f.write("# Paper 2 title audit, second packet (40 items)\n\nSee INSTRUCTIONS.md. Item: write-in (Census occupation).\n\n")
        for r in pk.itertuples():
            f.write(f"- **{r.item}**: {r.write_in}  ({r.occupation})\n")
    (OUT / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)
    (OUT / "pc_codes.csv").write_text("item,category,unsure,coded_at\n")
    print(json.dumps({"positive": int((d.group == "positive").sum()), "ordinary": int((d.group == "ordinary").sum()),
                      "pool_matched_2024_excluding_first_audit": int(len(pool))}))


if __name__ == "__main__":
    main()
