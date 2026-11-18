"""Paper 2, post-freeze item P7 (docs/decisions.md, 2026-11-11): the broad software-linked unit and the
narrow software unit documented (member codes, titles and May employment shares in 2013, 2019 and
2025, from the OEWS national files), and a bounded sensitivity of robustness 10 to the 25 unreleased
tech-industry cells (registered: 0; upper bound: each unreleased cell at min(occupation residual,
industry residual), each occupation's tech employment capped at its national employment), run with the
registered estimator and 2,000 size-matched triples from default_rng([20261111, 7]); the registered
share is rerun on an identically seeded generator for a like-for-like comparison. Writes
software_units.json; prints shares and estimates only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/software_units.py
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent


def members_table(lay: dict, unit_ids: list) -> dict:
    out = {}
    for y, mem in lay["members"].items():
        nat = P.oews_national(int(y)).set_index("occ")
        codes = sorted({c for u in unit_ids for c in mem.get(u, [])})
        emp = nat.reindex(codes).emp
        emp = pd.to_numeric(emp, errors="coerce")
        tot = emp.sum()
        out[str(y)] = [{"code": c, "title": str(nat.title.get(c, "")), "emp": None if np.isnan(e) else float(e),
                        "share": None if np.isnan(e) else float(e / tot)} for c, e in zip(codes, emp)]
    return out


def industry_rows() -> pd.DataFrame:
    p = P._manual("oesm19in4.zip")
    cols = ("naics", "occ_code", "o_group", "tot_emp")
    with zipfile.ZipFile(p) as z:
        m = next(n for n in z.namelist() if re.search(r"nat4d_M2019_dl\.xlsx$", n))
        with z.open(m) as fh:
            d = pd.read_excel(fh, dtype=str, usecols=lambda c: str(c).strip().lower() in cols)
    d.columns = [str(c).strip().lower() for c in d.columns]
    d = d[d.naics.str.strip().isin(P.TECH_NAICS_2019)]
    return d.assign(naics=d.naics.str.strip(), occ_code=d.occ_code.str.strip(),
                    o_group=d.o_group.str.strip().str.lower(),
                    emp=pd.to_numeric(d.tot_emp, errors="coerce"))


def upper_share(lay: dict) -> tuple[pd.Series, dict]:
    d = industry_rows()
    det = d[d.o_group == "detailed"].copy()
    tot = d[d.occ_code == "00-0000"].set_index("naics").emp
    nat = pd.to_numeric(P.oews_national(2019).set_index("occ").emp, errors="coerce")
    rel_ind = det.groupby("naics").emp.sum()                      # released detailed cells
    rel_occ = det.groupby("occ_code").emp.sum()
    miss = det[det.emp.isna()].copy()
    miss["r_ind"] = miss.naics.map(tot - rel_ind)
    miss["r_occ"] = miss.occ_code.map(nat) - miss.occ_code.map(rel_occ).fillna(0)
    miss["fill"] = miss[["r_ind", "r_occ"]].min(axis=1).clip(lower=0)
    # cap: an occupation's tech employment cannot exceed its national employment
    for occ, g in miss.groupby("occ_code"):
        room = nat.get(occ, np.nan) - rel_occ.get(occ, 0.0)
        if np.isfinite(room) and g.fill.sum() > room:
            miss.loc[g.index, "fill"] = g.fill * room / g.fill.sum()
    det.loc[miss.index, "emp"] = miss.fill
    tech = det.groupby("occ_code").emp.sum()
    out = {}
    for u, cs in lay["members"][2019].items():
        den = nat.reindex(cs)
        out[u] = (float(tech.reindex(cs).fillna(0.0).sum() / den.sum())
                  if den.notna().all() and den.sum() > 0 else np.nan)
    s = pd.Series(out, name="ctrl_tech_share")
    info = {"unreleased_cells": int(len(miss)), "fill_total": float(miss.fill.sum()),
            "unreleased_occupations": int(miss.occ_code.nunique())}
    return s, info


def main() -> None:
    c = A.cfg()
    lay = P.h4_layout((2013, 2019, 2025))
    ln = P.h4_layout((2013, 2019, 2025), software="narrow")
    out = {"label": "post-freeze P7 (docs/decisions.md 2026-11-11)",
           "broad_members": members_table(lay, lay["groups"]["software"]),
           "narrow_members": members_table(ln, ln["groups"]["software"])}
    panel = P.h4_panel(lay)
    cpi = P.cpi_may()
    reg = P.tech_share(lay)
    up, info = upper_share(lay)
    sw = lay["groups"]["software"]
    e19 = panel.loc[[u for u in sw if u in panel.index], "emp19"]
    out["tech_share_software"] = {"registered": float((reg.reindex(e19.index) * e19).sum() / e19.sum()),
                                  "upper": float((up.reindex(e19.index) * e19).sum() / e19.sum()), **info}
    res = {}
    for name, s in (("registered_share_fresh_draws", reg), ("upper_bound_share", up)):
        rng = np.random.default_rng([20261111, 7])
        r = A.h4_tech_control(panel, lay, rng, c, cpi, s, ("software",))
        res[name] = {k: {kk: r["software"][k][kk] for kk in ("est", "ci90", "ci95", "p")}
                     for k in ("H4a", "H4b")}
    out["r10_bounds"] = res
    (HERE / "software_units.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("tech_share_software", "r10_bounds")}, indent=1, default=float))
    for k in ("broad_members", "narrow_members"):
        for y, rows in out[k].items():
            print(k, y, [(r["code"], round(r["share"], 3) if r["share"] is not None else None) for r in rows])


if __name__ == "__main__":
    main()
