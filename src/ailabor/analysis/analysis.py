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
               cpi: dict, groups: tuple = ("software",), exposure: bool = True) -> dict:
    """Section 6.4: beta_4 for each listed group (the software unit, strict, author decision
    2026-11-05; S6: data and research scientists), H4a log employment and H4b log real mean
    wage (CPI-U May), WLS with May-y0 weights on the lagged long difference and E, the group as
    one aggregated unit; 2,000 size-matched placebo triples (summed May-y0 employment within a
    factor 2 of the group's; donors with May 2019 employment >= 50,000; all three groups' units
    left out of the donors) and the exact inverted 90% and 95% intervals. Units with a member
    missing employment (any year) drop from both outcomes, with a member missing its mean wage
    from H4b (counted). `exposure=False` is robustness 9."""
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
                               exposure=exposure)
                res[lab] = {"est": f["est"], "se_hc1": f["se_hc1"], "triples": info,
                            "no_qualifying_triples": True}
                continue
            f = est.h4_fit(d, outcome, grp, trip, y0=y0, y1=y1, lag0=lag0, cpi=cpi,
                           exposure=exposure)
            plac = np.asarray(f.pop("placebo"))
            res[lab] = {**f, "placebo_sd": float(np.std(plac)), "triples": info,
                        "margin": est.margin_position(f["ci90"], c["margins"][lab.lower()])}
        out[gname] = res
    return out


def h4_all(rng: np.random.Generator, c: dict, panel_of=None, cpi: dict | None = None,
           layout_of=None) -> dict:
    """H4 and its companions on the REAL OEWS values (run only): H4a/H4b with BH over the
    software family and labels; S6 (data and research scientists); the placebo date (8: May
    2013 -> 2019 on the May 2007 -> 2013 lag); robustness 9 (no exposure term) and 11 (May 2024 as
    the end point, labelled overlapping) and the narrow software-only unit (robustness, author
    decision 2026-11-06). Research scientists: no qualifying triple (author decision 2026-11-06),
    so the point estimate only. `panel_of` (default p2_load.h4_panel) and `cpi` are
    replaced only by the shape check, which passes simulated values."""
    panel_of = panel_of or P.h4_panel
    layout_of = layout_of or (lambda ys, sw="strict": P.h4_layout(ys, software=sw))
    cpi = cpi if cpi is not None else P.cpi_may()
    G3 = ("software", "data_scientists", "research_scientists")
    lay = P.h4_layout((2013, 2019, 2025))
    panel = panel_of(lay)
    res = {"main": analyse_h4(panel, lay, rng, c, cpi, G3),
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
               cpi={y: 1.0 for y in ("07", "13", "19", "24", "25")})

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
            "narrow_dropped_codes": r["r_narrow_software_unit"]["dropped_codes"],
            "software_members": {int(k): len(v) for k, v in r["software_members"].items()}}


# --------------------------------------------------------------------------- stage 2: H2 items

def h2_items() -> dict:
    """Sections 4.2-4.4: new tasks (diff rule, threshold 80), incumbent and post window, outside
    the rater-validation half; comparators (4.3); AI-mention flags counted and logged BEFORE any
    rating; the blinded, shuffled item list (occupation title, task text) for the rater."""
    c = cfg()
    rel = P.onet_statements()
    ups = T.new_tasks(rel)
    val, h2occ = sec.validation_half(sorted(P.onet_table(c["task_diff"]["last_release"]).occ
                                            .unique()), c["rater"]["validation_seed"])
    new = ups[ups.new & ups.incumbent & (ups.window == "post") & ups.occ.isin(h2occ)]
    comp = T.draw_comparators(new, rel)
    flags = {"new_flagged": int(new.ai_flag.sum()), "new": len(new),
             "comparators_flagged": int(comp.ai_flag.sum()), "comparators": len(comp)}
    items = pd.concat([new.assign(is_new=1), comp.assign(is_new=0)], ignore_index=True)
    items["item"] = [f"i{i:06d}" for i in range(len(items))]
    INTERIM.mkdir(parents=True, exist_ok=True)
    items.to_parquet(INTERIM / "h2_items_key.parquet")
    blind = items[["item", "occ", "text"]].sample(frac=1.0, random_state=c["comparator"]["seed"])
    blind.to_parquet(INTERIM / "h2_items_blind.parquet")
    (INTERIM / "h2_flag_counts.json").write_text(json.dumps(flags, indent=1))
    return {"updates": ups, "flags": flags, "validation_occ": val, "h2_occ": h2occ}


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
    ratings = INTERIM / "ratings" / "primary.parquet"
    items = INTERIM / "h2_items_key.parquet"
    if not (ratings.exists() and items.exists()):
        raise SystemExit("H2 needs the rater's output: run p2_run --stage items, then the rater "
                         "(GPU, after the author confirms it is free), then p2_run again")
    res["h2"] = analyse_h2(pd.read_parquet(items), pd.read_parquet(ratings), c)
    res["holm"] = est.holm([res["h1"]["permutation"]["p"], res["h2"]["primary"]["p"]]).tolist()
    res["labels"] = {
        "H1": est.label(res["holm"][0], res["h1"]["fepois"]["ci90"], c["margins"]["h1"]),
        "H2": est.label(res["holm"][1], res["h2"]["primary"]["ci90"], c["margins"]["h2"])}
    res["h4"] = h4_all(rng, c)
    raise NotImplementedError("S5 (QCEW) and S7 (PUMS) assembly and robustness 10 (tech-industry "
                              "share) are not yet written; see docs/decisions.md 2026-11-06")
