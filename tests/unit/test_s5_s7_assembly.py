"""Paper 2, S5 (QCEW) and S7 (ACS PUMS) assembly on synthetic inputs: no file is read.

S5: the 5415 series and the NAICS 54-excluding-5415 comparison (employment difference; weekly wage
from total wages / employment / 13), undisclosed quarters dropped and listed, the publishers and
518 kept as pre/post-2022 segments (never spliced), and analyse_s5's BH family {5415 emp, 5415
wage} within each branch. S7: categories, group flags (software codes, top tercile of E), SDR
totals and shares (shares of each variable sum to one, changes = difference of the two years).
"""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_analysis as A


def _qcew(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2010Q1", "2026Q1", freq="Q")
    rows = []
    for code, base in (("54", 9e6), ("5415", 2.2e6), ("5112", 4e5), ("513210", 5e5), ("518", 3e5)):
        for i, q in enumerate(idx):
            if code == "5112" and q >= pd.Period("2022Q1", "Q"):
                continue
            if code == "513210" and q < pd.Period("2022Q1", "Q"):
                continue
            emp = base * np.exp(0.006 * i + rng.normal(0, 0.005))
            wage = 1500 * np.exp(0.008 * i + rng.normal(0, 0.005))
            rows.append({"quarter": q, "own": "5", "industry": code, "emp": emp, "wage": wage,
                         "wages": wage * emp * 13, "disclosed": True})
        rows.append({"quarter": idx[0], "own": "1", "industry": code, "emp": 1.0, "wage": 1.0,
                     "wages": 13.0, "disclosed": True})
    d = pd.DataFrame(rows)
    d.loc[(d.industry == "518") & (d.quarter == pd.Period("2016Q3", "Q")), "disclosed"] = False
    return d


def _cpi():
    idx = pd.period_range("2009Q1", "2026Q3", freq="Q")
    return pd.Series(np.linspace(210, 335, len(idx)), index=idx)


def test_s5_series_comparison_segments():
    c = A.cfg()
    q = _qcew()
    s = A.s5_series(q, _cpi(), c)
    f = s["series"]["5415"]
    assert len(f) == 65 and f.index.min() == pd.Period("2010Q1", "Q")
    cmp_ = s["comparison"]["54_excl_5415"]
    a = q[(q.industry == "54") & (q.own == "5")].set_index("quarter")
    b = q[(q.industry == "5415") & (q.own == "5")].set_index("quarter")
    t = pd.Period("2018Q2", "Q")
    emp = a.emp[t] - b.emp[t]
    assert cmp_.log_emp[t] == pytest.approx(np.log(emp))
    w = (a.wages[t] - b.wages[t]) / emp / 13
    assert cmp_.log_real_wage[t] == pytest.approx(np.log(w) - np.log(_cpi()[t]))
    sp = s["segments"]["software_publishers"]
    assert sp["pre"].index.max() == pd.Period("2021Q4", "Q")
    assert sp["post"].index.min() == pd.Period("2022Q1", "Q")
    seg518 = s["segments"]["data_processing_518"]
    assert seg518["pre"].attrs["dropped_quarters"] == ["2016Q3"]
    with pytest.raises(ValueError):
        A.s5_series(pd.concat([q, q.iloc[[0]]]), _cpi(), c)


def test_analyse_s5_family_and_branches():
    c = A.cfg()
    r = A.analyse_s5(A.s5_series(_qcew(), _cpi(), c), c, fixedb_reps=2000)
    assert set(r["bh"]) == {"ts", "rw"}
    assert set(r["bh"]["ts"]) == {"5415:log_emp", "5415:log_real_wage"}
    assert r["54_excl_5415"]["role"].startswith("comparison")
    for y in ("log_emp", "log_real_wage"):
        assert {"ts", "rw", "pretest", "matters"} <= set(r["5415"][y])
    assert r["segments"]["software_publishers"]["codes"] == ("5112", "513210")


def _pums(n=3000, seed=0, year=2019):
    rng = np.random.default_rng(seed + year)
    occ = rng.choice(["1010", "1021", "1022", "2000", "3000", "4000", "5000"], n)
    d = pd.DataFrame({"OCCP": occ, "AGEP": rng.integers(16, 80, n), "SCHL": rng.integers(1, 25, n),
                      "SEX": rng.integers(1, 3, n), "RAC1P": rng.integers(1, 10, n),
                      "HISP": rng.choice([1, 1, 1, 2, 3], n), "DIVISION": rng.integers(1, 10, n),
                      "PWGTP": rng.integers(5, 60, n)})
    for i in range(1, 81):
        d[f"PWGTP{i}"] = np.maximum(1, d.PWGTP + rng.integers(-5, 6, n))
    return d


def test_s7_frames_and_shares(monkeypatch):
    c = A.cfg()
    monkeypatch.setattr(A, "_units", lambda codes, year: codes)
    E = pd.Series({"1010": 2.0, "1021": 1.5, "1022": 1.0, "2000": -1.0, "3000": 0.0,
                   "4000": 0.5, "5000": 1.2})
    fr, wt = A.s7_inputs(E, c, persons=lambda y: _pums(year=y))
    f = fr[2019]
    assert f.software.sum() == f.unit.isin(["1010", "1021", "1022"]).sum()
    cut = np.quantile(E, 2 / 3)
    assert (f.top_tercile == f.unit.map(E).gt(cut)).all()
    assert set(f.age) <= {"22-29", "30-44", "45-64", "other"}
    r = A.analyse_s7(fr, wt)
    for grp in ("software", "top_tercile"):
        for v in A.S7_VARS:
            tot = sum(x["2019"]["share"] for x in r[grp][v].values())
            assert tot == pytest.approx(1.0)
            for x in r[grp][v].values():
                assert x["change"]["change"] == pytest.approx(x["2024"]["share"] - x["2019"]["share"])
        e = r[grp]["employment_2019"]
        w0, wr = wt[2019]
        sel = fr[2019][grp].to_numpy(bool)
        xr = wr[sel].sum(0)
        assert e["se"] == pytest.approx(np.sqrt(4 / 80 * np.sum((xr - w0[sel].sum()) ** 2)))
