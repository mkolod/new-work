"""Paper 2: the pre-registered analysis on the REAL inputs (preregistration/p2_new_work.md,
sections 4-11), called only by the guarded runner `p2_run` after the prereg-p2-v1 tag.

Stages (the rater sits between them and runs on the shared Spark GPU only after the author
confirms it is free, section 4.4 [Q8]):
  1. `titles()`   new-title counts from the write-ins and index editions (4.1), every rule;
  2. `h2_items()` the H2 and S1 task sample (4.2-4.3): new incumbent tasks of the post window,
                  their comparators, the AI-mention flags (counts logged before any rating), the
                  blinded item file for the rater;
  3. `run_all()`  every estimate of sections 6-11 from stages 1-2, the ratings and OEWS, QCEW and
                  PUMS; written to findings.yaml by p2_run whatever its sign.
`analyse_h1` and `analyse_h3` take counts and the layout only, so the same code runs in the shape
check (section 13.8) on the real layout with simulated counts (`shape_check`), before the freeze.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ailabor.analysis import p2_calibration as CAL
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_secondary as sec
from ailabor.analysis import p2_text as T
from ailabor.utils import io

TAG = P.TAG
OUT = io.ROOT / "papers" / "p2_new_work" / "analysis"
INTERIM = io.paths()["interim"] / "p2"
SEED = 20261105


def cfg() -> dict:
    return T.config()


def frozen() -> bool:
    return P.has_tag()


def config_complete(c: dict | None = None) -> list[str]:
    """Placeholders that must be filled before the tag (section 0.1 step 6): returns the list of
    open items; the runner refuses while it is not empty."""
    c = c or cfg()
    open_items = []
    if c["title_matching"].get("acss_threshold") is None:
        open_items.append("title_matching.acss_threshold (4.1 d)")
    if not c.get("rater", {}).get("models"):
        open_items.append("rater.models (4.4, Q8)")
    for k, v in c.get("pending", {}).items():
        open_items.append(f"pending.{k}: {v}")
    return open_items


# --------------------------------------------------------------------------- stage 1: titles

def _units(codes: pd.Series, year: int) -> pd.Series:
    if year == 2009:
        return codes
    m = P.census2018_to_pums().set_index("census2018").pums
    pums = set(m.values)
    return codes.map(lambda x: x if x in pums else m.get(x, x))


def _index_on_units(edition: str) -> pd.DataFrame:
    """An index edition with its codes mapped to the H1 units (a title under a split code is
    listed under every target unit; used by the within-code rules only)."""
    ix = P.index_edition(edition)
    vint = ix.vintage.iloc[0]
    if vint == "census2002":
        return ix
    m = P.to_pums(ix.code, vint)
    return ix.merge(m, left_on="code", right_on="from")[["title", "pums"]].rename(
        columns={"pums": "code"})


def titles() -> dict:
    """Section 4.1 and robustness 1-4, 13: counts k, n by unit for each sample and rule."""
    c = cfg()
    R, before = P.reference_editions()
    wi = {y: P.writeins(y).assign(code=lambda d, y=y: _units(d.code, y)) for y in (2009, 2019,
                                                                             2024)}
    idx = {e: T.TitleIndex(_index_on_units(e)) for e in {*R.values(), *before.values(), "2016"}}
    out = {}
    for y in (2009, 2019, 2024):
        out[("exact", y)] = T.count_new_titles(wi[y], idx[R[y]], "exact")
    for y in (2019, 2024):
        out[("fuzzy", y)] = T.count_new_titles(wi[y], idx[R[y]], "fuzzy")
        out[("one_index", y)] = T.count_new_titles(wi[y], idx["2016"], "exact")
        out[("within_code", y)] = T.count_new_titles(wi[y], idx[R[y]], "within_code")
        out[("no_covid", y)] = T.count_new_titles(wi[y], idx[R[y]], "exact", drop_covid=True)
        d = wi[y].assign(norm=wi[y].title.map(T.normalise_title))
        d = d[d.title.map(T.valid_title) & (d.norm != "")]
        thr = c["title_matching"]["acss_threshold"]
        d["new"] = [T.acss_new(t, k, idx[R[y]], idx[before[y]], thr) for t, k in
                    zip(d.norm, d.code)]
        out[("acss", y)] = d.groupby("code").agg(k=("new", "sum"), n=("new", "size")).reset_index()
        d["ai"] = d.norm.map(T.ai_title)
        out[("ai_title", y)] = d[["code", "ai"]]
    out["additions"] = T.index_additions(_index_on_units("2022"), _index_on_units("2019"))
    out["blank_entries"] = {y: int((~wi[y].title.map(T.valid_title)).sum()) for y in wi}
    return out


def wide(counts0: pd.DataFrame, counts1: pd.DataFrame, lay: pd.DataFrame) -> pd.DataFrame:
    """k0, n0, k1, n1 by unit with E and the group terms; units without exposure (military
    codes, fishing and hunting: no OEWS employment) drop out and are counted."""
    a = counts0.set_index("code")[["k", "n"]].rename(columns={"k": "k0", "n": "n0"})
    b = counts1.set_index("code")[["k", "n"]].rename(columns={"k": "k1", "n": "n1"})
    w = a.join(b, how="outer").fillna(0)
    L = lay.set_index("occ")[["E", "S", "DS", "RS", "major", "emp21"]]
    w = w.join(L, how="left")
    w.attrs["dropped_no_exposure"] = w.index[w.E.isna()].tolist()
    return w[w.E.notna()]


# --------------------------------------------------------------------------- H1, H3 (6.1, 6.3, 8)

def analyse_h1(w: pd.DataFrame, rng: np.random.Generator, c: dict,
               pre_draws: list[pd.DataFrame] | None = None) -> dict:
    """H1 on wide counts: the CR1 PPML (estimator of record fepois, binomial form beside it), the
    permutation p of record (999 draws, D-2.8), level effects by tercile, and the pre-trend with
    the relative-magnitude widening and the wording gate when the 2009 draws are given."""
    long = pd.concat([pd.DataFrame({"occ": w.index, "t": 2019, "k": w.k0, "n": w.n0,
                                    "E": w.E}),
                      pd.DataFrame({"occ": w.index, "t": 2024, "k": w.k1, "n": w.n1, "E": w.E})])
    long = long[long.n > 0]
    keep = long.groupby("occ").k.transform("sum") > 0
    rec = {"fepois": est.ppml_fepois(long[keep], ["E"], 2024)["E"],
           "binomial": est.ppml_twosample(w, ["E"]),
           "permutation": est.permutation_p(w, "E", rng, c["inference"]["h1_permutations"]),
           "terciles": est.level_by_tercile(w),
           "K19": int(w.k0.sum()), "K24": int(w.k1.sum()), "N19": int(w.n0.sum()),
           "N24": int(w.n1.sum()), "units": len(w)}
    ci = rec["fepois"]["ci95"]
    if pre_draws is not None:
        pre = est.pretrend(pre_draws, "E")
        rec["pretrend"] = pre
        rec["rr"] = {str(m): est.rr_widen(ci, pre["est"], m) for m in c["inference"]["rr_mbar"]}
        rec["wording"] = est.wording_gate(pre, ci)
    rec["mde"] = est.mde(rec["fepois"]["se"])
    rec["margin"] = est.margin_position(rec["fepois"]["ci90"], c["margins"]["h1"])
    return rec


def analyse_h3(w: pd.DataFrame, rng: np.random.Generator, c: dict) -> dict:
    """H3 (descriptive, D-2.5): beta_3 with count-matched placebo sets (factor 2 on the 2019
    new-title count) of three non-group occupations, same major group first, and the exact
    inverted 90% and 95% randomisation intervals; S6: data and research scientists' terms."""
    r3 = est.ppml_twosample(w, ["E", "S", "DS", "RS"])
    d = w.reset_index().rename(columns={"index": "occ", "code": "occ"})
    donors = d[(d.S == 0) & (d.DS == 0) & (d.RS == 0)][["occ", "major", "k0"]]
    target = float(d.loc[d.S == 1, "k0"].sum())
    sets, info = est.placebo_sets_matched(donors, "major", "15", 3,
                                          c["inference"]["h3_random_sets"], rng, "k0", target,
                                          c["inference"].get("match_ratio", 2.0))
    ri = est.group_ri(w, "S", sets, ["E"], ["DS", "RS"])
    return {"fit": r3, "ri_p": ri["p"], "ri_p_plus1": ri["p_plus1"],
            "n_placebo": ri["n_placebo"], "n_separated": ri.get("n_separated", 0),
            "ci95": est.ri_interval_exact(ri["est"], ri["placebo"], 0.05),
            "ci90": est.ri_interval_exact(ri["est"], ri["placebo"], 0.10),
            "placebo": np.asarray(ri["placebo"]).tolist(), "sets": info, "label": "descriptive"}


def pre_draws(c09: pd.DataFrame, xw: pd.DataFrame, w: pd.DataFrame, rng: np.random.Generator,
              draws: int) -> list[pd.DataFrame]:
    """Section 8: 2009 counts on 2002 codes allocated to the units (draws), each joined with the
    2019 counts as (k0, n0) = 2009, (k1, n1) = 2019."""
    al = est.Allocator(xw[xw.occ.isin(w.index)], list(w.index))
    out = []
    for _ in range(draws):
        a = al.draw(c09, rng).set_index("occ")
        out.append(pd.DataFrame({"k0": a.k, "n0": a.n, "k1": w.k0, "n1": w.n0}, index=w.index)
                   .join(w[["E"]]))
    return out


# --------------------------------------------------------------------------- shape check (13.8)

def shape_check(seed: int = SEED, size: str = "large", phi: float = 3.0, perms: int | None = None,
                n_random: int | None = None, draws: int | None = None) -> dict:
    """Section 13.8: analyse_h1 and analyse_h3 once on the REAL layout (units, write-in counts,
    exposure, groups, the 2002 -> 2018 crosswalk) with SIMULATED new-title counts (negative
    binomial, no planted effect, the stand-in layout's occupation effects and target totals:
    about 2,000 (large) or 500 (small) new titles per sample; sec 12). No outcome is read.
    Allocation shares: OEWS May 2021 employment as a labelled stand-in for the 2019 ACS shares
    the run uses."""
    from ailabor.analysis import p2_sim as sim
    c = cfg()
    rng = np.random.default_rng(seed)
    lay = P.h1_layout_real()
    lay = lay[lay.E.notna()].reset_index(drop=True)
    n19, n24 = lay.n2019.to_numpy(), lay.n2024.to_numpy()
    a = rng.normal(0, 0.8, len(lay))
    target = 2000 if size == "large" else 500
    base = target / np.sum(n19 * np.exp(a))
    k19 = np.minimum(sim.nb_counts(n19 * base * np.exp(a), phi, rng), n19)
    k24 = np.minimum(sim.nb_counts(n24 * base * np.exp(a), phi, rng), n24)
    c0 = pd.DataFrame({"code": lay.occ, "k": k19, "n": n19})
    c1 = pd.DataFrame({"code": lay.occ, "k": k24, "n": n24})
    w = wide(c0, c1, lay)
    n09 = P.writein_counts(2009)
    xw = P.xwalk_2009(lay.set_index("occ").emp21)
    c09 = pd.DataFrame({"code02": n09.index, "n": n09.values})
    r09 = base * np.exp(rng.normal(0, 0.8, len(c09)))
    c09["k"] = np.minimum(sim.nb_counts(c09.n.to_numpy() * r09, phi, rng), c09.n)
    c = {**c, "inference": {**c["inference"], **({"h1_permutations": perms} if perms else {}),
                            **({"h3_random_sets": n_random} if n_random else {})}}
    pres = pre_draws(c09, xw, w, rng, draws or c["inference"]["allocation_draws"])
    h1 = analyse_h1(w, rng, c, pres)
    h3 = analyse_h3(w, rng, c)
    h3.pop("placebo")
    return {"label": "SHAPE CHECK: real layout, simulated counts (no outcome)", "size": size,
            "phi": phi, "units": len(w), "h1": h1, "h3": h3,
            "xwalk_2009": {"codes02": int(xw.code02.nunique()), "pairs": len(xw),
                           "split_codes": int((xw.groupby("code02").size() > 1).sum()),
                           "unmapped_codes02": sorted(set(n09.index) - set(xw.code02))}}


# --------------------------------------------------------------------------- H4 (6.4, 8, 9, S6)

def _yy(lay: dict) -> tuple[str, str, str]:
    return tuple(f"{y % 100:02d}" for y in lay["years"])


def analyse_h4(panel: pd.DataFrame, lay: dict, rng: np.random.Generator, c: dict,
               cpi: dict, groups: tuple = ("software",), exposure: bool = True,
               controls: tuple = (), keep_placebo: bool = False) -> dict:
    """Section 6.4: beta_4 for each listed group (the software unit, strict, author decision
    2026-11-05; S6: data and research scientists), H4a log employment and H4b log real mean
    wage (CPI-U May), WLS with May-y0 weights on the lagged long difference and E, the group as
    one aggregated unit; 2,000 size-matched placebo triples (summed May-y0 employment within a
    factor 2 of the group's; donors with May 2019 employment >= 50,000; all three groups' units
    left out of the donors) and the exact inverted 90% and 95% intervals. Units with a member
    missing employment (any year) drop from both outcomes, with a member missing its mean wage
    from H4b (counted). `exposure=False` is robustness 9; `controls` (columns ctrl_*, e.g. the
    tech-industry share of robustness 10) enter the long difference as covariates."""
    lag0, y0, y1 = _yy(lay)
    inf = c["inference"]
    left_out = sorted(set().union(*lay["groups"].values()))
    d_emp = panel.drop(index=panel.attrs.get("dropped_emp_missing", []), errors="ignore")
    d_wage = d_emp.drop(index=panel.attrs.get("wage_missing", []), errors="ignore")
    out: dict = {"years": list(lay["years"]), "n_units": {"emp": len(d_emp), "wage": len(d_wage)}}
    for gname in groups:
        res: dict = {"units": lay["groups"][gname]}
        for lab, outcome, d in (("H4a", "emp", d_emp), ("H4b", "wage", d_wage)):
            grp = [u for u in lay["groups"][gname] if u in d.index]
            if len(grp) < len(lay["groups"][gname]) or not grp:
                res[lab] = {"missing_group_unit": True}
                continue
            target = float(d.loc[grp, f"emp{y0}"].sum())
            trip, info = est.donor_triples_matched(d, left_out, inf["h4_min_employment"],
                                                   inf["h4_random_sets"], rng, target,
                                                   inf.get("match_ratio", 2.0), col=f"emp{y0}")
            if not trip:              # no qualifying triple: estimate only, no inference
                f = est.h4_fit(d, outcome, grp, [], y0=y0, y1=y1, lag0=lag0, cpi=cpi,
                               exposure=exposure, controls=list(controls))
                res[lab] = {"est": f["est"], "se_hc1": f["se_hc1"], "triples": info,
                            "no_qualifying_triples": True}
                continue
            f = est.h4_fit(d, outcome, grp, trip, y0=y0, y1=y1, lag0=lag0, cpi=cpi,
                           exposure=exposure, controls=list(controls))
            plac = np.asarray(f.pop("placebo"))
            res[lab] = {**f, "placebo_sd": float(np.std(plac)), "triples": info,
                        "margin": est.margin_position(f["ci90"], c["margins"][lab.lower()])}
            if keep_placebo:                  # figure 4 (section 14) draws them
                res[lab]["placebo"] = plac.tolist()
        out[gname] = res
    return out


def h4_all(rng: np.random.Generator, c: dict, panel_of=None, cpi: dict | None = None,
           layout_of=None, tech_of=None) -> dict:
    """H4 and its companions on the REAL OEWS values (run only): H4a/H4b with BH over the
    software family and labels; S6 (data and research scientists); the placebo date (8: May
    2013 -> 2019 on the May 2007 -> 2013 lag); robustness 9 (no exposure term) and 11 (May 2024 as
    the end point, labelled overlapping) and the narrow software-only unit (robustness, author
    decision 2026-11-06). Research scientists: no qualifying triple (author decision 2026-11-06),
    so the point estimate only. Robustness 10 (author decision 2026-11-07): the main years with
    the May 2019 tech-industry employment share (p2_load.tech_share) as a covariate, all three
    groups. `panel_of` (default p2_load.h4_panel), `tech_of` (default p2_load.tech_share) and
    `cpi` are replaced only by the shape check, which passes simulated values."""
    panel_of = panel_of or P.h4_panel
    tech_of = tech_of or P.tech_share
    layout_of = layout_of or (lambda ys, sw="strict": P.h4_layout(ys, software=sw))
    cpi = cpi if cpi is not None else P.cpi_may()
    G3 = ("software", "data_scientists", "research_scientists")
    lay = P.h4_layout((2013, 2019, 2025))
    panel = panel_of(lay)
    res = {"main": analyse_h4(panel, lay, rng, c, cpi, G3, keep_placebo=True),
           "dropped": {"no_exposure": lay["dropped_no_exposure"],
                       "emp_missing": panel.attrs["dropped_emp_missing"],
                       "wage_missing": panel.attrs["wage_missing"]},
           "software_members": lay["software_members"]}
    sw = res["main"]["software"]
    ps = [sw[h].get("p", np.nan) for h in ("H4a", "H4b")]
    if not np.any(np.isnan(ps)):
        q = est.bh(ps).tolist()
        res["bh"] = q
        res["labels"] = {h: est.label(q[i], sw[h]["ci90"], c["margins"][h.lower()],
                                      secondary=True) for i, h in enumerate(("H4a", "H4b"))}
    res["r9_no_exposure"] = analyse_h4(panel, lay, rng, c, cpi, exposure=False)
    res["r10_tech_share"] = h4_tech_control(panel, lay, rng, c, cpi, tech_of(lay), G3)
    lp = P.h4_layout((2007, 2013, 2019))
    res["placebo_date"] = analyse_h4(panel_of(lp), lp, rng, c, cpi, G3)
    ln = layout_of((2013, 2019, 2025), "narrow")
    res["r_narrow_software_unit"] = {
        **analyse_h4(panel_of(ln), ln, rng, c, cpi),
        "dropped_codes": ln["narrow_dropped_codes"],
        "label": "robustness: narrow software-only unit (strict unit is the record)"}
    l24 = P.h4_layout((2013, 2019, 2024))
    res["r11_may2024"] = {**analyse_h4(panel_of(l24), l24, rng, c, cpi),
                          "label": "overlapping (May 2024 pools 2021-24, partly pre)"}
    return res


def r11_may2024(c: dict) -> dict:
    """Deviation 2 (docs/decisions.md, 2026-11-09): robustness 11 alone, on the corrected
    aggregate_units, with a fresh generator from SEED (the frozen run drew it after every other
    H4 result, so its placebo draws differ from that position; the design is unchanged)."""
    rng = np.random.default_rng(SEED)
    l24 = P.h4_layout((2013, 2019, 2024))
    return {"r11_may2024": {**analyse_h4(P.h4_panel(l24), l24, rng, c, P.cpi_may()),
                            "label": "overlapping (May 2024 pools 2021-24, partly pre)"},
            "deviation": 2}


def h4_tech_control(panel: pd.DataFrame, lay: dict, rng: np.random.Generator, c: dict,
                    cpi: dict, share: pd.Series, groups: tuple) -> dict:
    """Robustness 10 (6.5, section 9 item 10; author decision 2026-11-07): H4 on the main years
    with each unit's May 2019 employment share in NAICS 5112, 5182 and 5415 as a covariate in the
    long difference. Units without a share (national May 2019 employment missing) are dropped
    and listed; the aggregated group and each placebo triple take the May 2019 employment-
    weighted mean of their units' shares (= their pooled share)."""
    d = panel.join(share.rename("ctrl_tech_share"), how="left")
    miss = sorted(d.index[d.ctrl_tech_share.isna()])
    d = d.drop(index=miss)
    d.attrs.update({k: [u for u in panel.attrs.get(k, []) if u in d.index]
                    for k in ("dropped_emp_missing", "wage_missing")})
    r = analyse_h4(d, lay, rng, c, cpi, groups, controls=("ctrl_tech_share",))
    return {**r, "dropped_no_share": miss,
            "not_released_cells": share.attrs.get("not_released"),
            "label": "robustness 10: May 2019 tech-industry employment share as a covariate"}


def _sim_panel(lay: dict, rng: np.random.Generator) -> pd.DataFrame:
    u = lay["units"][lay["units"].E.notna()]
    d = u[["E", "emp21"]].copy()
    e = u.emp21.to_numpy() * np.exp(rng.normal(0, 0.3, len(u)))
    w = 60000 * np.exp(rng.normal(0, 0.4, len(u)))
    for y in _yy(lay):
        d[f"emp{y}"], d[f"wage{y}"] = e, w
        e = e * np.exp(rng.normal(0, 0.20, len(u)))
        w = w * np.exp(rng.normal(0, 0.10, len(u)))
    d.attrs.update({"dropped_emp_missing": [], "wage_missing": []})
    return d


def h4_shape_check(seed: int = SEED, n_random: int = 200) -> dict:
    """Section 13.8 for H4: h4_all end to end on the REAL H4 layouts (units, members, exposure,
    groups of h4_layout; main years, placebo date, May 2024 end point) with SIMULATED employment
    and wages (no OEWS value read): May 2013 (or 2007) employment = May 2021 employment x
    lognormal noise (sd 0.3), then lognormal long differences (sd 0.20 employment, 0.10 wages),
    no planted effect; wages lognormal around 60,000; CPI 1. Returns the structure, counts and
    which groups have qualifying triples (estimates are of simulated data)."""
    rng = np.random.default_rng(seed)
    c = cfg()
    c = {**c, "inference": {**c["inference"], "h4_random_sets": n_random}}
    r = h4_all(rng, c, panel_of=lambda lay: _sim_panel(lay, rng),
               cpi={y: 1.0 for y in ("07", "13", "19", "24", "25")},
               tech_of=lambda lay: pd.Series(rng.beta(0.5, 8.0, len(lay["members"][2019])),
                                             index=list(lay["members"][2019])))

    def brief(block):
        return {g: {h: {"n_triples": v[h].get("triples", {}).get("n_found"),
                        "no_qualifying_triples": bool(v[h].get("no_qualifying_triples", False)),
                        "has_ci": "ci90" in v[h]} for h in ("H4a", "H4b")}
                for g, v in block.items() if isinstance(v, dict) and "H4a" in v}
    return {"label": "SHAPE CHECK: real H4 layout, simulated OEWS values (no outcome)",
            "main": brief(r["main"]), "n_units": r["main"]["n_units"],
            "labels_computed": "labels" in r, "r9": brief(r["r9_no_exposure"]),
            "placebo_date": brief(r["placebo_date"]), "r11": brief(r["r11_may2024"]),
            "r_narrow": brief(r["r_narrow_software_unit"]),
            "r10": brief(r["r10_tech_share"]),
            "narrow_dropped_codes": r["r_narrow_software_unit"]["dropped_codes"],
            "software_members": {int(k): len(v) for k, v in r["software_members"].items()}}


# --------------------------------------------------------------------------- S5 (10.5, 8, Q12)

def _s5_frame(emp: pd.Series, wage: pd.Series, disclosed: pd.Series, cpi: pd.Series,
              name: str) -> pd.DataFrame:
    d = pd.DataFrame({"emp": emp, "wage": wage, "disclosed": disclosed}).sort_index()
    d = d[d.disclosed.astype(bool) & (d.emp > 0) & (d.wage > 0)]
    out = pd.DataFrame({"log_emp": np.log(d.emp),
                        "log_real_wage": np.log(d.wage) - np.log(cpi.reindex(d.index))},
                       index=d.index)
    out.attrs.update({"name": name, "dropped_quarters": sorted(
        str(q) for q in set(emp.index) - set(d.index))})
    return out


def s5_series(q: pd.DataFrame, cpi: pd.Series, c: dict) -> dict:
    """Section 10.5 with Q12's fallback (no dual-coded quarter): quarterly log employment and log
    real average weekly wage (CPI-U NSA quarterly mean), private ownership. Returns
    {"series": {5415}, "comparison": {NAICS 54 excluding 5415: employment 54 - 5415, weekly wage
    from total quarterly wages / employment / 13}, "segments": {software publishers 5112 before
    2022Q1 and 513210 from it; 518 before and from 2022Q1; never spliced}}. An undisclosed
    quarter is dropped from its series and listed (attrs)."""
    s5 = c["s5"]
    d = q[q.own == s5["own"]]
    if d.duplicated(["industry", "quarter"]).any():
        raise ValueError("more than one QCEW row per industry and quarter (own 5)")
    by = {k: g.set_index("quarter") for k, g in d.groupby("industry")}
    out: dict = {"series": {}, "comparison": {}, "segments": {}}
    for code in s5["series"]:
        g = by[code]
        out["series"][code] = _s5_frame(g.emp, g.wage, g.disclosed, cpi, code)
    cm = s5["comparison"]
    a, b = by[cm["total"]], by[cm["minus"]]
    ix = a.index.intersection(b.index)
    emp = a.emp[ix] - b.emp[ix]
    wage = (a.wages[ix] - b.wages[ix]) / emp / 13.0
    out["comparison"][cm["name"]] = _s5_frame(emp, wage, a.disclosed[ix] & b.disclosed[ix], cpi,
                                              cm["name"])
    for name, sg in s5["segments"].items():
        brk = pd.Period(sg["break"], "Q")
        pre = by[sg["pre"]][by[sg["pre"]].index < brk]
        post = by[sg["post"]][by[sg["post"]].index >= brk]
        out["segments"][name] = {
            "pre": _s5_frame(pre.emp, pre.wage, pre.disclosed, cpi, f"{name} {sg['pre']} pre"),
            "post": _s5_frame(post.emp, post.wage, post.disclosed, cpi,
                              f"{name} {sg['post']} post"),
            "codes": (sg["pre"], sg["post"]), "break": sg["break"]}
    return out


def analyse_s5(series: dict, c: dict, fixedb_reps: int = 20000) -> dict:
    """Section 10.5 and 8: both pretest branches (never a headline, D-2.7) for log employment
    (Delta 5%) and log real wage (Delta 3%) of 5415 and of the comparison series; BH at 10% over
    the S5 family {5415 employment, 5415 wages} within each branch, with labels; the segment
    series of the publishers and 518 are reported as series only (Q12: never spliced)."""
    s5 = c["s5"]
    kw = {"fit": tuple(s5["fit"]), "pre": tuple(s5["pretest"]), "post_start": s5["post_start"],
          "bw_coef": c["inference"]["s5_bandwidth_coef"], "fixedb_reps": fixedb_reps}
    marg = {"log_emp": c["margins"]["s5_emp"], "log_real_wage": c["margins"]["s5_wage"]}
    out: dict = {}
    for kind in ("series", "comparison"):
        for name, f in series[kind].items():
            out[name] = {"role": "S5 family" if kind == "series" else "comparison (no family)",
                         "dropped_quarters": f.attrs.get("dropped_quarters", []),
                         "last_quarter": str(f.index.max())}
            for y, delta in marg.items():
                out[name][y] = est.s5_branches(f[y].dropna(), delta, **kw)
    fam = [(n, y) for n in series["series"] for y in marg]
    out["bh"] = {}
    for br in ("ts", "rw"):
        q = est.bh([out[n][y][br]["p"] for n, y in fam]).tolist()
        out["bh"][br] = {f"{n}:{y}": {"q": q[i], "label": est.label(
            q[i], out[n][y][br]["ci90"], marg[y], secondary=True)} for i, (n, y) in enumerate(fam)}
    out["segments"] = {name: {"codes": sg["codes"], "break": sg["break"],
                              "pre_quarters": [str(sg["pre"].index.min()), str(sg["pre"].index.max())],
                              "post_quarters": [str(sg["post"].index.min()),
                                                str(sg["post"].index.max())],
                              "label": "series only, pre and post 2022 separately (Q12)"}
                       for name, sg in series["segments"].items()}
    return out


# --------------------------------------------------------------------------- S7 (10.7, 11)

def _cat(x: pd.Series, bins: dict) -> pd.Series:
    out = pd.Series("other", index=x.index, dtype=object)
    for k, (lo, hi) in bins.items():
        out[(x >= lo) & (x <= hi)] = k
    return out


def s7_frame(p: pd.DataFrame, E: pd.Series, year: int, c: dict,
             cut: float | None = None) -> pd.DataFrame:
    """Section 10.7: employed persons with their PUMS unit, the group flags (software group; top
    tercile of exposure: E above the upper tercile cut of E across the H1 units, unweighted as
    level_by_tercile; E for every PUMS code with exposure, so occupations without write-ins are
    classified too) and the categories. cut defaults to the tercile of E itself."""
    g, s7 = c["groups"], c["s7"]
    unit = _units(p.OCCP, year)
    cut = float(np.quantile(E.dropna(), 2 / 3)) if cut is None else cut
    e = unit.map(E)
    race = pd.Series("hispanic", index=p.index, dtype=object)
    nh = p.HISP.astype(int) == 1
    for k, codes in s7["race"].items():
        race[nh & p.RAC1P.astype(int).isin(codes)] = k
    return pd.DataFrame({
        "unit": unit, "software": unit.isin(g["software_census"]),
        "top_tercile": e > cut,
        "age": _cat(p.AGEP.astype(int), s7["age_bins"]),
        "education": _cat(p.SCHL.fillna(0).astype(int), s7["education"]),
        "sex": p.SEX.astype(int).map({1: "male", 2: "female"}), "race": race,
        "division": p.DIVISION.astype(int).astype(str)}, index=p.index).assign(year=year)


S7_VARS = ("age", "education", "sex", "race", "division")


def sdr_total(w0: np.ndarray, wr: np.ndarray) -> dict:
    """Weighted count with the ACS SDR variance 4/80 sum_r (X_r - X_0)^2."""
    x0, xr = float(np.sum(w0)), wr.sum(0)
    se = float(np.sqrt(4 / wr.shape[1] * np.sum((xr - x0) ** 2)))
    return {"total": x0, "se": se, "ci95": (x0 - est.Z975 * se, x0 + est.Z975 * se)}


def analyse_s7(frames: dict, weights: dict) -> dict:
    """Section 10.7: for the software group and the top-exposure tercile, weighted employment
    (SDR interval) and the share of each category of age, education, sex, race and Hispanic
    origin and census division in 2019 and 2024, and the change (SDR, independent samples).
    frames: {year: s7_frame}; weights: {year: (PWGTP (n,), PWGTP1-80 (n, 80))} aligned."""
    out: dict = {"label": "descriptive composition (not a causal effect by group)"}
    for grp in ("software", "top_tercile"):
        r: dict = {}
        sel = {y: frames[y][grp].to_numpy(bool) for y in frames}
        for y in frames:
            w0, wr = weights[y]
            r[f"employment_{y}"] = sdr_total(w0[sel[y]], wr[sel[y]])
            r[f"n_{y}"] = int(sel[y].sum())
        for v in S7_VARS:
            cats = sorted(set().union(*[set(frames[y].loc[sel[y], v]) for y in frames]))
            rows = {}
            for k in cats:
                f = {y: (frames[y].loc[sel[y], v] == k).to_numpy(float) for y in frames}
                (y0, y1) = sorted(frames)
                a = sec.sdr_share(f[y0], weights[y0][0][sel[y0]], weights[y0][1][sel[y0]])
                b = sec.sdr_share(f[y1], weights[y1][0][sel[y1]], weights[y1][1][sel[y1]])
                ch = sec.sdr_change(f[y0], weights[y0][0][sel[y0]], weights[y0][1][sel[y0]],
                                    f[y1], weights[y1][0][sel[y1]], weights[y1][1][sel[y1]])
                rows[k] = {str(y0): a, str(y1): b, "change": ch}
            r[v] = rows
        out[grp] = r
    return out


def s7_inputs(E: pd.Series, c: dict, persons=None, E_all: pd.Series | None = None
              ) -> tuple[dict, dict]:
    """Frames and weights for analyse_s7 from the PUMS person files (run only). E: exposure of
    the H1 units (sets the tercile cut); E_all: exposure of every PUMS code (default E)."""
    persons = persons or P.pums_persons
    cut = float(np.quantile(E.dropna(), 2 / 3))
    E_all = E if E_all is None else E_all
    frames, weights = {}, {}
    for y in (2019, 2024):
        p = persons(y)
        frames[y] = s7_frame(p, E_all, y, c, cut)
        weights[y] = (p.PWGTP.to_numpy(float),
                      p[[f"PWGTP{i}" for i in range(1, 81)]].to_numpy(float))
    return frames, weights


# --------------------------------------------------------------------------- stage 2: H2 items

def _onet_titles() -> pd.Series:
    """O*NET 31.0 occupation titles (Occupation Data; metadata) by O*NET-SOC code."""
    import zipfile
    with zipfile.ZipFile(P._onet_zip(cfg()["task_diff"]["last_release"])) as z:
        m = next(n for n in z.namelist() if n.endswith("Occupation Data.txt"))
        t = pd.read_csv(z.open(m), sep="\t", dtype=str)
    return t.set_index("O*NET-SOC Code").Title


def _write_set(name: str, key: pd.DataFrame, occ_title: pd.Series, text: pd.Series,
               seed: int) -> None:
    """The item key (kept from the rater) and the blinded, shuffled file the rater reads: item,
    occ_title, text only."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    key.to_parquet(INTERIM / f"{name}_items_key.parquet")
    blind = pd.DataFrame({"item": key["item"].to_numpy(), "occ_title": occ_title.to_numpy(),
                          "text": text.to_numpy()}).sample(frac=1.0, random_state=seed)
    blind.to_parquet(INTERIM / f"{name}_items_blind.parquet")


def s3_title_frame() -> pd.DataFrame:
    """2024 write-ins on H1 units with their normalised title and the primary new-title rule
    against R(2024) (4.1), for S3's items. Text: after the tag only."""
    R, _ = P.reference_editions()
    wi = P.writeins(2024).assign(code=lambda d: _units(d.code, 2024))
    idx = T.TitleIndex(_index_on_units(R[2024]))
    d = wi.assign(norm=wi.title.map(T.normalise_title))
    d = d[d.title.map(T.valid_title) & (d.norm != "")]
    d["new"] = [T.is_new_title(t, idx, "exact") for t in d.norm]
    return d[["code", "norm", "new"]]


def h2_items() -> dict:
    """Sections 4.2-4.5 and 10.3, the items stage (after the tag): new tasks (diff rule,
    threshold 80), incumbent and post window, outside the rater-validation half, with their
    comparators (4.3) and the AI-mention flags counted and logged BEFORE any rating (H2, S4, robustness
    7 and 8); the non-incumbent new statements of the post window (4.2, reported separately);
    Emerging Tasks "New" with comparators (robustness 6); S3's title items. Each set gets a key
    and a blinded, shuffled file for the rater; the update events (metadata) are kept for S1."""
    from ailabor.analysis import p2_assembly as AS
    c = cfg()
    seed = c["comparator"]["seed"]
    rel = P.onet_statements()
    ups = T.new_tasks(rel)
    INTERIM.mkdir(parents=True, exist_ok=True)
    ups.drop(columns=["text"]).to_parquet(INTERIM / "updates.parquet")   # metadata, for S1
    val, h2occ = sec.validation_half(sorted(P.onet_table(c["task_diff"]["last_release"]).occ
                                            .unique()), c["rater"]["validation_seed"])
    titles = _onet_titles()
    new = ups[ups.new & ups.incumbent & (ups.window == "post") & ups.occ.isin(h2occ)]
    comp = T.draw_comparators(new, rel)
    flags = {"new_flagged": int(new.ai_flag.sum()), "new": len(new),
             "comparators_flagged": int(comp.ai_flag.sum()), "comparators": len(comp)}
    items = pd.concat([new.assign(is_new=1), comp.assign(is_new=0)], ignore_index=True)
    items["item"] = [f"i{i:06d}" for i in range(len(items))]
    _write_set("h2", items.drop(columns="text"), items.occ.map(titles), items.text, seed)
    (INTERIM / "h2_flag_counts.json").write_text(json.dumps(flags, indent=1))
    ni = ups[ups.new & ~ups.incumbent & (ups.window == "post") & ups.occ.isin(h2occ)].copy()
    ni["item"] = [f"n{i:06d}" for i in range(len(ni))]
    _write_set("noninc", ni.drop(columns="text"), ni.occ.map(titles), ni.text, seed)
    r6 = AS.r6_items(P.emerging_tasks(), h2occ, T.window)
    rel6 = dict(rel)
    r6c = T.draw_comparators(r6[r6.release.isin(rel6)], rel) if len(r6) else r6.iloc[:0]
    k6 = r6_ids(pd.concat([r6.assign(is_new=1), r6c.assign(is_new=0)], ignore_index=True))
    k6["item"] = [f"r{i:06d}" for i in range(len(k6))]
    _write_set("r6", k6.drop(columns="text"), k6.occ.map(titles), k6.text, seed)
    s3 = AS.s3_items(s3_title_frame(), c["comparator"]["per_new_task"], seed)
    s3["item"] = [f"t{i:06d}" for i in range(len(s3))]
    ptitle = P.pums_members().drop_duplicates("pums").set_index("pums").title
    tt = yaml_title_task()
    _write_set("s3", s3, s3.occ.map(ptitle), s3.title.map(lambda x: tt.format(title=x)), seed)
    counts = {"h2": len(items), "noninc": len(ni), "r6": len(k6), "s3": len(s3)}
    (INTERIM / "item_counts.json").write_text(json.dumps(counts, indent=1))
    return {"updates": ups, "flags": flags, "counts": counts, "validation_occ": val,
            "h2_occ": h2occ}


def r6_ids(k6: pd.DataFrame) -> pd.DataFrame:
    """Post-freeze deviation 1 (2026-11-09, docs/decisions.md): Emerging Tasks carry negative integer
    placeholder IDs and their comparators O*NET's text Task IDs, so task_id mixed int and str and
    could not be written. task_id and pair_id are stored as text, as in the H2 set, so the pairing
    of h2_sample (comparator pair_id against new task_id) is unchanged."""
    k6 = k6.copy()
    k6["task_id"] = k6.task_id.map(lambda v: str(int(v)) if isinstance(v, (int, float, np.integer,
                                                                          np.floating)) else str(v))
    if "pair_id" in k6:
        k6["pair_id"] = k6.pair_id.map(lambda v: v if pd.isna(v) else (
            str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)))
    return k6


def yaml_title_task() -> str:
    import yaml
    return yaml.safe_load((OUT / "rater" / "prompts.yaml").read_text())["title_task"]


def analyse_h2(items: pd.DataFrame, ratings: pd.DataFrame, c: dict) -> dict:
    """H2 (6.2): theta primary (flagged excluded) and secondary (all), CR3 by occupation."""
    d = items.merge(ratings[["item", "score"]], on="item")
    new = d[d.is_new == 1]
    comp = d[d.is_new == 0]
    out = {}
    for name, prim in (("primary", True), ("all_statements", False)):
        s = T.h2_sample(new, comp, primary=prim)
        f = est.within_gap(s.score.to_numpy(float), s.is_new.to_numpy(float), s.occ.to_numpy())
        f["mde"] = est.mde(f["se"])
        f["margin"] = est.margin_position(f["ci90"], c["margins"]["h2"])
        out[name] = f
    out["flagged_new"] = sec.mean_with_ci(new.loc[new.ai_flag, "score"].to_numpy(float),
                                          new.loc[new.ai_flag, "occ"].to_numpy())
    return out


# --------------------------------------------------------------------------- stage 3: all

def run_all(inputs: dict | None = None) -> dict:
    """Every pre-specified result. Requires stage 1, the H2 ratings (data/interim/p2/ratings/
    primary.parquet: item, label, score) and the OEWS files; refuses otherwise."""
    if not frozen():
        raise PermissionError(f"the real analysis runs only after the {TAG} tag exists")
    c = cfg()
    rng = np.random.default_rng(SEED)
    lay = P.h1_layout_real()
    t = titles()
    res: dict = {"tag": TAG}
    w = wide(t[("exact", 2019)], t[("exact", 2024)], lay)
    res["dropped_no_exposure"] = w.attrs.get("dropped_no_exposure", [])
    shares = P.pums_persons(2019).groupby("OCCP").PWGTP.sum()
    shares.index = _units(pd.Series(shares.index, index=shares.index), 2019).values
    xw = P.xwalk_2009(shares.groupby(level=0).sum())
    c09 = t[("exact", 2009)].rename(columns={"code": "code02"})
    res["h1"] = analyse_h1(w, rng, c, pre_draws(c09, xw, w, rng,
                                                c["inference"]["allocation_draws"]))
    res["h3"] = analyse_h3(w, rng, c)
    for rule in ("fuzzy", "one_index", "within_code", "no_covid", "acss"):
        wr = wide(t[(rule, 2019)], t[(rule, 2024)], lay)
        res[f"h1_{rule}"] = est.ppml_fepois(
            pd.concat([pd.DataFrame({"occ": wr.index, "t": y, "k": wr[f"k{i}"],
                                     "n": wr[f"n{i}"], "E": wr.E})
                       for i, y in ((0, 2019), (1, 2024))]).query("n > 0"), ["E"], 2024)["E"]
    add = t["additions"].merge(t[("exact", 2019)][["code"]], on="code", how="right").fillna(0)
    ix19 = _index_on_units("2019").groupby("code").size().rename("n_old")
    add = add.set_index("code").join(ix19).join(lay.set_index("occ")[["E"]]).dropna()
    res["additions_2022"] = est.additions_on_exposure(add)
    res["nu"] = {str(y): sec.nu_rate(w[f"k{i}"].to_numpy(), w[f"n{i}"].to_numpy(),
                                     c["nu_years"][str(y)])
                 for i, y in ((0, 2019), (1, 2024))}
    items = INTERIM / "h2_items_key.parquet"
    if not items.exists():
        raise SystemExit("H2 needs the items stage: run p2_run --stage items, then the rater "
                         "(GPU, after the author confirms it is free), then p2_run again")
    res["h2"] = analyse_h2(pd.read_parquet(items), _ratings("h2"), c)
    res["holm"] = est.holm([res["h1"]["permutation"]["p"], res["h2"]["primary"]["p"]]).tolist()
    res["labels"] = {
        "H1": est.label(res["holm"][0], res["h1"]["fepois"]["ci90"], c["margins"]["h1"]),
        "H2": est.label(res["holm"][1], res["h2"]["primary"]["ci90"], c["margins"]["h2"])}
    res["h4"] = h4_all(rng, c)
    res["s5"] = analyse_s5(s5_series(P.qcew_long(), P.cpi_quarterly(), c), c)
    res["s7"] = analyse_s7(*s7_inputs(w.E, c, E_all=P.exposure_pums().set_index("occ").E))
    res.update(secondary_all(w, t, res, rng, c))
    res["calibrated"] = calibrated_all(res, c)
    return res


def _ratings(name: str, kind: str = "exposure", role: str = "primary") -> pd.DataFrame:
    from ailabor.analysis import p2_rater as RT
    f = RT.ratings_path(name, kind, role)
    if not f.exists():
        raise SystemExit(f"missing rater output {f}: run the rater on set {name} ({kind}, "
                         f"{role}) after the author confirms the GPU is free")
    return pd.read_parquet(f)


def secondary_all(w: pd.DataFrame, t: dict, res: dict, rng: np.random.Generator, c: dict,
                  inputs: dict | None = None) -> dict:
    """The items wired on 2026-11-07 (author decision D): S1-S4, H1 heterogeneity (10.8),
    robustness 5-9 and 12, the placebo treatments (8), the non-incumbent statements (4.2), the
    secondary BH families (7) and section 11. `inputs` replaces the file reads (simulated-data
    tests); in the run every input comes from the real files and the rater's outputs."""
    from ailabor.analysis import p2_assembly as AS
    g = c["groups"]
    perms = c["inference"]["h1_permutations"]
    d2 = c["margins"]["h2"]
    i = inputs or {}

    def get(k, f):
        return i[k] if k in i else f()

    out: dict = {}
    items = get("h2_items", lambda: pd.read_parquet(INTERIM / "h2_items_key.parquet"))
    prim = get("h2_primary", lambda: _ratings("h2"))
    ups = get("updates", lambda: pd.read_parquet(INTERIM / "updates.parquet"))
    Eon = get("onet_E", lambda: AS.onet_exposure(
        pd.read_csv(io.latest_pull("eloundou_gpts") / "occ_level.csv"), P.oews2021_weights()))
    out["s1"] = AS.analyse_s1(AS.s1_updates(ups, Eon))
    out["s2"] = AS.analyse_s2(AS.s2_frame({y: t[("ai_title", y)] for y in (2019, 2024)}, w.E,
                                          g["software_census"]))
    s3k = get("s3_items", lambda: pd.read_parquet(INTERIM / "s3_items_key.parquet"))
    out["s3"] = AS.analyse_gap(s3k, get("s3_primary", lambda: _ratings("s3")), d2,
                               "secondary S3 (titles, new vs existing)")
    out["s4"] = AS.analyse_s4(items, get("h2_why", lambda: _ratings("h2", "why_human")))
    q = est.bh([out["s1"]["panel"]["p"], out["s3"]["p"]]).tolist()
    out["bh_s1_s3"] = {"S1": q[0], "S3": q[1], "note": "S2 is descriptive (no test)"}
    oews21 = get("oews21", lambda: P.oews_pums(2021))
    out["heterogeneity"] = AS.heterogeneity(w, oews21.wage, get(
        "degree", lambda: P.degree_share_2019()))
    out["r5_unweighted"] = {"label": "not applicable: the write-in samples carry no weights "
                                     "(layout 2026-11-05), so H1 and H3 are unweighted already"}
    k6 = get("r6_items", lambda: pd.read_parquet(INTERIM / "r6_items_key.parquet"))
    out["r6_emerging_tasks"] = (AS.r6_gap(k6, get("r6_primary", lambda: _ratings("r6")), d2)
                                if len(k6) else {"label": "robustness 6: no item"})
    out["r7_core"] = AS.r7_core(items, prim, d2)
    out["r8_second_model"] = AS.r8_check(items, get("h2_check", lambda: _ratings(
        "h2", "exposure", "check")), d2)
    out["r8_human_comparators"] = AS.r8_human(items, prim, get(
        "human", P.eloundou_task_labels), d2)
    out["r9_h3_no_exposure"] = AS.h3_no_exposure(w, rng, c)
    Es = get("measures", P.exposure_measures_pums)
    out["r12_measures"] = AS.measures(w, Es, P.MEASURES_12, rng, perms, "robustness 12")
    qm = est.bh([v["permutation"]["p"] for v in out["r12_measures"].values()]).tolist()
    out["bh_measures"] = dict(zip(P.MEASURES_12, qm))
    out["placebo_treatments"] = AS.measures(w, Es, P.PLACEBO_TREATMENTS, rng, perms,
                                            "placebo treatment (8)")
    nk = get("noninc_items", lambda: pd.read_parquet(INTERIM / "noninc_items_key.parquet"))
    out["noninc_statements"] = (AS.noninc_report(nk, get("noninc_primary",
                                                         lambda: _ratings("noninc")))
                                if len(nk) else {})
    out["magnitudes"] = AS.magnitudes(
        w, get("oews25", lambda: P.oews_pums(2025)), oews21.wage, {**res, **out},
        g["software_census"], get("h4_group", lambda: h4_group_levels(oews21)), rng)
    return out


def calibrated_all(res: dict, c: dict, inputs: dict | None = None) -> dict:
    """Section 4.4, level calibration (preregistered sensitivity; author decisions 2026-11-09):
    every level-based result recomputed exactly as the raw one with x~ = a_g + b_g x in place of
    x, each rater with its own map from its own validation labels; uncertainty = variance given
    the map + bootstrap of the map (p2_calibration). Primary rater: H2's theta (primary and all
    statements), the mean rated exposure of flagged new statements and of the non-incumbent
    statements (4.2), robustness 7, robustness 8 with human-labelled comparators (only the rated
    new tasks calibrated), S3 (titles, task-estimated map, labelled so) and theta's restatement in
    section 11; check rater: robustness 8 (second model). Ranking-based results (agreement, the
    author-subsample kappa, S4) are reported once, raw. `inputs` replaces the file reads
    (simulated-data tests; keys of secondary_all plus val_primary, val_check: occupation means,
    s3_groups: PUMS code -> SOC major group)."""
    from ailabor.analysis import p2_assembly as AS
    cc = c["rater"]["calibration"]
    d2 = c["margins"]["h2"]
    i = inputs or {}

    def get(k, f):
        return i[k] if k in i else f()

    items = get("h2_items", lambda: pd.read_parquet(INTERIM / "h2_items_key.parquet"))
    prim = get("h2_primary", lambda: _ratings("h2"))
    check = get("h2_check", lambda: _ratings("h2", "exposure", "check"))
    human = get("human", P.eloundou_task_labels)
    s3k = get("s3_items", lambda: pd.read_parquet(INTERIM / "s3_items_key.parquet"))
    s3p = get("s3_primary", lambda: _ratings("s3"))
    nk = get("noninc_items", lambda: pd.read_parquet(INTERIM / "noninc_items_key.parquet"))
    nkp = (get("noninc_primary", lambda: _ratings("noninc")) if len(nk)
           else pd.DataFrame(columns=["item", "score"]))
    s3g = get("s3_groups", lambda: CAL.pums_major(P.pums_members()))
    out: dict = {"label": CAL.LABEL, "maps": {}, "files": {}}
    maps, boot = {}, {}
    for role in ("primary", "check"):
        if f"val_{role}" in i:
            om = i[f"val_{role}"]
        else:
            om, files = CAL.validation_occ_means(c["rater"][role])
            out["files"][role] = files
        maps[role] = CAL.fit_map(om, cc["min_occ"])
        boot[role] = CAL.bootstrap_maps(om, cc["bootstrap_draws"], cc["bootstrap_seed"],
                                        cc["min_occ"])
        out["maps"][role] = {"model": c["rater"][role], **CAL.report_map(maps[role]),
                             "validation_occupations": int(len(om))}
    g_h2 = pd.Series(CAL.soc_major(items.occ).to_numpy(), index=items["item"].to_numpy())
    g_nk = pd.Series(CAL.soc_major(nk.occ).to_numpy() if len(nk) else [],
                     index=nk["item"].to_numpy() if len(nk) else [], dtype=object)
    g_s3 = pd.Series(s3k.occ.astype(str).map(s3g).to_numpy(), index=s3k["item"].to_numpy())

    def primary_block(m: dict) -> dict:
        p = CAL.apply_ratings(prim, g_h2, m)
        h2 = analyse_h2(items, p, c)
        r = {"h2_primary": h2["primary"], "h2_all_statements": h2["all_statements"],
             "flagged_new": h2["flagged_new"], "r7_core": AS.r7_core(items, p, d2),
             "r8_human_comparators": AS.r8_human(items, p, human, d2),
             "s3": AS.analyse_gap(s3k, CAL.apply_ratings(s3p, g_s3, m), d2,
                                  "secondary S3 (titles, new vs existing; task-estimated map)")}
        if len(nk):
            for k, v in AS.noninc_report(nk, CAL.apply_ratings(nkp, g_nk, m)).items():
                r[f"noninc:{k}"] = v
        return r

    def check_block(m: dict) -> dict:
        return {"r8_second_model": AS.r8_check(items, CAL.apply_ratings(check, g_h2, m), d2)}

    out["primary"] = CAL.calibrated_block(primary_block, maps["primary"], boot["primary"], d2)
    out["check"] = CAL.calibrated_block(check_block, maps["check"], boot["check"], d2)
    th = out["primary"]["h2_primary"]
    out["section11"] = {"shelter_percentile": est.h2_shelter(th["est"]),
                        "label": "section 11 H2 restatement at the calibrated theta"}
    out["noninc_statements"] = {k.split(":", 1)[1]: out["primary"].pop(k)
                                for k in [k for k in out["primary"] if k.startswith("noninc:")]}
    return out


def h4_group_levels(oews21: pd.DataFrame) -> dict:
    """May 2019 employment and mean wage of the strict software unit (section 11's H4 levels)
    and the May 2021 mean wage of the software occupations (worker units)."""
    lay = P.h4_layout((2013, 2019, 2025))
    pan = P.h4_panel(lay)
    u = [x for x in lay["groups"]["software"] if x in pan.index]
    e19 = float(pan.loc[u, "emp19"].sum())
    w19 = float(np.average(pan.loc[u, "wage19"], weights=pan.loc[u, "emp19"]))
    sw = oews21.reindex(cfg()["groups"]["software_census"]).dropna()
    return {"emp19": e19, "wage19": w19,
            "wage21": float(np.average(sw.wage, weights=sw.emp))}
