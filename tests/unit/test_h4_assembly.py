"""Paper 2, H4 assembly (p2_load.h4_panel, p2_analysis.analyse_h4) on synthetic inputs: no file
is read.

- unit employment is the sum over member codes and the unit wage the employment-weighted mean of
  members' mean wages; a member missing its wage drops the unit from H4b only;
- the software group is aggregated over all its units; the three groups' units never appear in
  a placebo triple; triples meet the factor-2 window on May-y0 employment;
- a group with no qualifying triple gets its estimate and no randomisation inference.
"""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P


def _layout(n=60, seed=0):
    rng = np.random.default_rng(seed)
    units = pd.DataFrame({"E": rng.normal(size=n), "emp21": rng.uniform(5e4, 3e5, n)},
                         index=pd.Index(range(n), name="occ"))
    members = {y: {u: [f"{u:02d}-{y}"] for u in range(n)} for y in (2013, 2019, 2025)}
    members[2025][0] = ["00-a", "00-b"]
    return {"units": units, "members": members, "years": (2013, 2019, 2025),
            "groups": {"software": [0, 1], "data_scientists": [2], "research_scientists": [3]}}


def _oews(lay, seed=1):
    rng = np.random.default_rng(seed)

    def f(y):
        rows = [{"occ": c, "emp": float(rng.uniform(6e4, 4e5)),
                 "a_mean": float(rng.uniform(3e4, 1.5e5))}
                for cs in lay["members"][y].values() for c in cs]
        d = pd.DataFrame(rows)
        if y == 2019:
            d.loc[d.occ == "05-2019", "a_mean"] = np.nan
        return d
    return {y: f(y) for y in lay["years"]}


def test_panel_sums_and_wage_means(monkeypatch):
    lay = _layout()
    o = _oews(lay)
    monkeypatch.setattr(P, "oews_national", lambda y: o[y])
    pan = P.h4_panel(lay)
    r = o[2025].set_index("occ")
    assert pan.loc[0, "emp25"] == pytest.approx(r.loc[["00-a", "00-b"], "emp"].sum())
    assert pan.loc[0, "wage25"] == pytest.approx(
        np.average(r.loc[["00-a", "00-b"], "a_mean"], weights=r.loc[["00-a", "00-b"], "emp"]))
    assert pan.attrs["wage_missing"] == [5] and pan.attrs["dropped_emp_missing"] == []


def test_analyse_h4_groups_triples_and_fallback(monkeypatch):
    lay = _layout()
    o = _oews(lay)
    monkeypatch.setattr(P, "oews_national", lambda y: o[y])
    pan = P.h4_panel(lay)
    c = A.cfg()
    c = {**c, "inference": {**c["inference"], "h4_random_sets": 50, "h4_min_employment": 5e4}}
    seen = []
    orig = A.est.donor_triples_matched

    def spy(*a, **k):
        t, info = orig(*a, **k)
        seen.append((t, info))
        return t, info
    monkeypatch.setattr(A.est, "donor_triples_matched", spy)
    cpi = {"13": 1.0, "19": 1.1, "25": 1.3}
    r = A.analyse_h4(pan, lay, np.random.default_rng(2), c, cpi,
                     ("software", "data_scientists"))
    assert "p" in r["software"]["H4a"] and "p" in r["data_scientists"]["H4b"]
    assert r["n_units"] == {"emp": 60, "wage": 59}
    for t, info in seen:
        lo, hi = info["window"]
        for tr in t:
            assert not set(tr) & {0, 1, 2, 3}
            assert lo <= pan.loc[list(tr), "emp19"].sum() <= hi
    # software target: both units summed
    assert seen[0][1]["window"][0] == pytest.approx(pan.loc[[0, 1], "emp19"].sum() / 2)
    # no qualifying triple: a group far smaller than any three donors
    pan2 = pan.copy()
    pan2.loc[3, ["emp13", "emp19", "emp25"]] = 1000.0
    r2 = A.analyse_h4(pan2, lay, np.random.default_rng(3), c, cpi, ("research_scientists",))
    assert r2["research_scientists"]["H4a"]["no_qualifying_triples"]
    assert np.isfinite(r2["research_scientists"]["H4a"]["est"])


def test_narrow_software_unit_robustness(monkeypatch):
    """Narrow unit: the strict software units are replaced by one unit of the listed codes, the
    strict units' other codes leave the run, and analyse_h4 runs on it with simulated values."""
    lay = _layout()
    lay["members"][2013][1] = ["01-2013", "99-x"]          # a non-software code in the strict unit
    lay["units"]["raw"] = lay["units"].E
    codes = {2013: ["00-2013", "01-2013"], 2019: ["00-2019", "01-2019"], 2025: ["00-a"]}
    ln = P.narrow_software(lay, codes, 0.3, 2e5)
    nid = ln["groups"]["software"][0]
    assert nid == 60 and 0 not in ln["units"].index and 1 not in ln["units"].index
    assert ln["members"][2025][nid] == ["00-a"] and ln["narrow_dropped_codes"][2013] == ["99-x"]
    assert ln["narrow_dropped_codes"][2025] == ["00-b", "01-2025"]
    assert np.isfinite(ln["units"].loc[nid, "E"])
    o = _oews(ln)
    monkeypatch.setattr(P, "oews_national", lambda y: o[y])
    pan = P.h4_panel(ln)
    c = A.cfg()
    c = {**c, "inference": {**c["inference"], "h4_random_sets": 50, "h4_min_employment": 5e4}}
    r = A.analyse_h4(pan, ln, np.random.default_rng(5), c, {"13": 1.0, "19": 1.0, "25": 1.0})
    assert r["software"]["units"] == [nid] and "p" in r["software"]["H4a"]


def test_config_research_scientists_without_inference():
    c = A.cfg()
    assert c["h4"]["no_inference_groups"] == ["research_scientists"]
    assert c["h4"]["narrow_software"]["2025"] == ["15-1251", "15-1252", "15-1253"]
