"""Paper 2, post-freeze P5/P6 companion (docs/decisions.md 2026-11-11): sample flow of the ACS write-in
samples (counts only; no text printed): rows, blank or invalid entries dropped, usable write-ins, unique
normalised strings, codes and H1 units covered, units without exposure. Writes title_flow.json.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/title_flow.py
"""
from __future__ import annotations

import json
from pathlib import Path

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent


def main() -> None:
    lay = P.h1_layout_real()
    withE = set(lay.loc[lay.E.notna(), "occ"])
    out = {}
    for y in (2009, 2019, 2024):
        raw = P.writeins(y)
        wi = raw.assign(code=lambda d: A._units(d.code, y))
        norm = wi.title.map(T.normalise_title)
        valid = wi.title.map(T.valid_title) & (norm != "")
        d = wi[valid]
        rec = {"rows": int(len(raw)), "dropped_blank_or_invalid": int((~valid).sum()), "usable": int(valid.sum()),
               "unique_normalised": int(norm[valid].nunique()), "codes": int(d.code.nunique())}
        if y != 2009:
            rec["units_with_exposure"] = int(d.code.isin(withE).groupby(d.code).first().sum())
            rec["usable_on_units_with_exposure"] = int(d.code.isin(withE).sum())
        out[str(y)] = rec
    (HERE / "title_flow.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
