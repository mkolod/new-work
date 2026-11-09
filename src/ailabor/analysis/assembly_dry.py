"""Paper 2: real-layout dry run of the S5, S7 and robustness-10 assembly (preregistration section
0.1 steps 2-3; docs/decisions.md 2026-11-07), before the prereg-p2-v1 tag.

It loads the real inputs (QCEW US000 quarters, the ACS PUMS 2019 and 2024 person files, the OEWS
May 2019 industry file) and checks shapes and keys only: quarters, codes, duplicate keys,
disclosure flags, window coverage, replicate-weight columns, code matches, missingness and
unweighted person counts. **It computes no outcome estimate**: no deviation, share, change,
employment total, wage or tech-industry share is computed or printed. It also confirms that the
guarded paths still refuse the real analysis before the tag.

Run: taskset -c <cores> python -m ailabor.analysis.p2_assembly_dry  (writes
papers/p2_new_work/analysis/dryrun/assembly_real_layout.json; logs to stdout)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P

OUT = A.OUT / "dryrun" / "assembly_real_layout.json"


def _q(p) -> str:
    return str(p)


def s5_check(c: dict) -> dict:
    t0 = time.time()
    q = P.qcew_long()
    s5 = c["s5"]
    codes = sorted({*s5["series"], s5["comparison"]["total"], s5["comparison"]["minus"],
                    *[x for sg in s5["segments"].values() for x in (sg["pre"], sg["post"])]})
    d = q[q.own == s5["own"]]
    out = {"rows_all_own": len(q), "own_codes": sorted(q.own.unique()),
           "duplicate_industry_quarter_own5": int(d.duplicated(["industry", "quarter"]).sum()),
           "codes": {}}
    win = {"pretest": [pd.Period(x, "Q") for x in s5["pretest"]],
           "fit": [pd.Period(x, "Q") for x in s5["fit"]]}
    post0 = pd.Period(s5["post_start"], "Q")
    for k in codes:
        g = d[d.industry == k]
        und = g.loc[~g.disclosed, "quarter"]
        out["codes"][k] = {
            "quarters": len(g), "first": _q(g.quarter.min()) if len(g) else None,
            "last": _q(g.quarter.max()) if len(g) else None,
            "undisclosed_quarters": [_q(x) for x in und],
            "undisclosed_in_windows": [_q(x) for x in und if any(a <= x <= b for a, b in
                                                                win.values()) or x >= post0],
            "nonpositive_or_missing_values": int(((g.emp <= 0) | g.emp.isna() | (g.wage <= 0)
                                                  | g.wage.isna() | g.wages.isna()).sum())}
    cpi = P.cpi_quarterly()
    allq = sorted(d.quarter.unique())
    out["cpi_quarters_missing"] = [_q(x) for x in allq if x not in cpi.index]
    s = A.s5_series(q, cpi, c)           # assembled series: lengths and ranges only
    shp = {}
    for kind in ("series", "comparison"):
        for name, f in s[kind].items():
            shp[name] = {"n": len(f), "first": _q(f.index.min()), "last": _q(f.index.max()),
                         "columns": list(f.columns), "nan": int(f.isna().sum().sum()),
                         "dropped_quarters": f.attrs["dropped_quarters"],
                         "fit_quarters": int(((f.index >= win["fit"][0])
                                              & (f.index <= win["fit"][1])).sum()),
                         "post_quarters": int((f.index >= post0).sum())}
    for name, sg in s["segments"].items():
        for part in ("pre", "post"):
            f = sg[part]
            shp[f"{name}:{part}"] = {"n": len(f), "first": _q(f.index.min()),
                                     "last": _q(f.index.max()),
                                     "dropped_quarters": f.attrs["dropped_quarters"]}
    out["assembled"] = shp
    out["seconds"] = round(time.time() - t0, 1)
    return out


def s7_check(c: dict) -> dict:
    t0 = time.time()
    lay = P.h1_layout_real()
    E = lay.set_index("occ").E
    E_all = P.exposure_pums().set_index("occ").E
    cut = float(np.quantile(E.dropna(), 2 / 3))
    out = {"pums_codes_with_E": int(E_all.notna().sum()), "h1_units_with_E": int(E.notna().sum())}
    for y in (2019, 2024):
        p = P.pums_persons(y)
        f = A.s7_frame(p, E_all, y, c, cut)
        rep = [f"PWGTP{i}" for i in range(1, 81)]
        out[str(y)] = {
            "employed_rows": len(p), "columns": len(p.columns),
            "replicate_weight_columns": int(sum(r in p for r in rep)),
            "nonpositive_main_weight": int((p.PWGTP <= 0).sum()),
            "negative_replicate_weights": int((p[rep] < 0).to_numpy().sum()),
            "occp_codes": int(p.OCCP.nunique()),
            "units_not_in_h1_layout": sorted(set(f.unit) - set(E.index)),
            "units_without_E": sorted(set(f.unit[f.unit.map(E_all).isna()])),
            "persons_in_units_without_E": int(f.unit.map(E_all).isna().sum()),
            "missing": {k: int(p[k].isna().sum()) for k in ("AGEP", "SCHL", "SEX", "RAC1P",
                                                            "HISP", "DIVISION")},
            "persons_software_unweighted": int(f.software.sum()),
            "persons_top_tercile_unweighted": int(f.top_tercile.sum()),
            "categories": {v: sorted(map(str, f[v].unique())) for v in A.S7_VARS}}
        del p, f
    out["seconds"] = round(time.time() - t0, 1)
    return out


def r10_check() -> dict:
    t0 = time.time()
    lay = P.h4_layout((2013, 2019, 2025))
    r = P.tech_share_layout(lay)
    r["seconds"] = round(time.time() - t0, 1)
    return r


def secondary_check(c: dict) -> dict:
    """Inputs of the items wired on 2026-11-07 (keys and shapes only; no text, no outcome):
    exposure measures on the H1 units (coverage counts), OEWS May 2021 (wages) and May 2025
    (codes only) on PUMS cells, O*NET Emerging Tasks metadata (no text, no post-window count),
    O*NET 31.0 titles for the H2 half, Eloundou Task IDs present in release 31.0."""
    from ailabor.analysis import p2_secondary as sec
    from ailabor.build import crosswalks as CW
    t0 = time.time()
    lay = P.h1_layout_real()
    units = set(lay.occ[lay.E.notna()])
    Es = P.exposure_measures_pums()
    out = {"h1_units": len(units),
           "measures_coverage": {m: int(v.reindex(sorted(units)).notna().sum())
                                 for m, v in Es.items()}}
    o21 = P.oews_pums(2021)
    out["oews2021_units_with_wage"] = int(o21.wage.reindex(sorted(units)).notna().sum())
    pums = P.pums2018_codes()
    codes25 = P.oews_codes(2025)
    m = CW.match_soc(pd.Series(codes25), pums[["census", "soc"]])
    out["oews2025_codes"] = len(codes25)
    out["oews2025_codes_matched_to_pums"] = int(m.soc.nunique())
    out["oews2025_codes_unmatched"] = sorted(set(codes25) - set(m.soc))
    rels = P.onet_releases()
    et = {}
    for r in rels:
        d = P.onet_table(r, "Emerging Tasks")
        if d.empty:
            continue
        et[r] = {"rows": len(d), "categories": sorted(d.category.dropna().unique().tolist()),
                 "domain_sources": sorted(d.domain_source.dropna().astype(str).unique().tolist())
                 if "domain_source" in d else [],
                 "unparsed_dates": int(d.date.isna().sum())}
    out["emerging_tasks_by_release"] = et
    occ31 = sorted(P.onet_table(c["task_diff"]["last_release"]).occ.unique())
    _, h2occ = sec.validation_half(occ31, c["rater"]["validation_seed"])
    titles = A._onet_titles()
    out["h2_half_occupations"] = len(h2occ)
    out["h2_half_without_title"] = int(sum(o not in titles.index for o in h2occ))
    ids = set(P.eloundou_task_labels().index)
    t31 = P.onet_table(c["task_diff"]["last_release"])
    out["eloundou_task_ids"] = len(ids)
    out["eloundou_task_ids_in_31_0"] = len(ids & set(t31.task_id.astype(float).astype(int)))
    out["pums_titles"] = int(P.pums_members().pums.nunique())
    out["seconds"] = round(time.time() - t0, 1)
    return out


def guard_check() -> dict:
    out = {"tag_exists": P.has_tag()}
    try:
        A.run_all()
        out["run_all"] = "RAN (guard failed)"
    except PermissionError as e:
        out["run_all"] = f"refused: {e}"
    try:
        P.emerging_tasks()
        out["emerging_text"] = "RAN (guard failed)"
    except PermissionError as e:
        out["emerging_text"] = f"refused: {e}"
    try:
        A.s3_title_frame()
        out["s3_titles"] = "RAN (guard failed)"
    except PermissionError as e:
        out["s3_titles"] = f"refused: {e}"
    try:
        P.writeins(2019)
        out["text_loader"] = "RAN (guard failed)"
    except PermissionError as e:
        out["text_loader"] = f"refused: {e}"
    from ailabor.analysis import p2_calibration as CAL
    try:
        CAL.validation_occ_means(A.cfg()["rater"]["primary"])
        out["calibration_maps"] = "RAN (guard failed)"
    except PermissionError as e:
        out["calibration_maps"] = f"refused: {e}"
    from ailabor.analysis import p2_run
    try:
        p2_run.check_frozen()
        out["p2_run"] = "passed (guard failed)"
    except SystemExit as e:
        out["p2_run"] = f"refused: {e}"
    out["raw_files_matching_provenance"] = p2_run.check_raw()
    return out


def main() -> None:
    c = A.cfg()
    res = {"label": "REAL-LAYOUT DRY RUN of the run_all inputs after H1-H4 (S1-S7, robustness 6-12, "
                    "placebo treatments, section 11): shapes and keys only, no outcome estimate", "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                 time.gmtime())}
    for k, f in (("guard", guard_check), ("secondary", lambda: secondary_check(c)),
                 ("r10", r10_check), ("s5", lambda: s5_check(c)), ("s7", lambda: s7_check(c))):
        print(f"[{time.strftime('%H:%M:%S')}] {k} ...", flush=True)
        res[k] = f()
        print(json.dumps(res[k], default=str)[:2000], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=lambda x: x.item()
                              if isinstance(x, np.generic) else str(x)))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
