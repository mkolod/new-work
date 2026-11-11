"""Paper 2, robustness 10 (preregistration 6.5, section 9 item 10; author decision 2026-11-07) and
the S5 p-values, on simulated data with known parameters.

- the tech-industry share enters H4's long difference as a covariate: with a planted share
  effect and a software group of high share, the controlled beta_4 recovers the planted group
  effect, the uncontrolled one does not;
- the aggregated group's share is the May 2019 employment-weighted mean of its units' shares,
  which equals the pooled share (sum of tech employment / sum of employment);
- p2_load.tech_share: pooled share by unit from industry and national rows, '**' cells as 0 and
  counted, NaN when a member lacks national employment;
- S5: each branch's p-value agrees with its 95% interval (fixed-b p from the same null draws),
  and the trend-stationary p is roughly uniform under the null.
"""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P


def _panel(n=400, beta4=0.08, gamma=-0.6, seed=0):
    """Units 0-2 are the software group (high tech share). dy = 0.02 + 0.03 E + 0.3 lag +
    gamma share + beta4 [group] + e. Employment levels built so the long differences are exact."""
    rng = np.random.default_rng(seed)
    E = rng.normal(size=n)
    share = rng.beta(0.6, 10.0, n)
    share[:3] = [0.55, 0.60, 0.50]
    lag = rng.normal(0.05, 0.1, n)
    e = rng.normal(0, 0.03, n)
    grp = np.zeros(n)
    grp[:3] = 1.0
    dy = 0.02 + 0.03 * E + 0.3 * lag + gamma * share + beta4 * grp + e
    emp19 = rng.uniform(6e4, 4e5, n)
    d = pd.DataFrame({"E": E, "emp21": emp19, "emp13": emp19 * np.exp(-lag), "emp19": emp19,
                      "emp25": emp19 * np.exp(dy), "wage13": 5e4, "wage19": 5e4, "wage25": 5e4,
                      "ctrl_tech_share": share}, index=pd.Index(range(n), name="occ"))
    return d


def test_control_recovers_planted_group_effect():
    d = _panel()
    grp = [0, 1, 2]
    with_c = est.h4_fit(d, "emp", grp, [], controls=["ctrl_tech_share"])
    without = est.h4_fit(d.drop(columns="ctrl_tech_share"), "emp", grp, [])
    # aggregate of three members with equal planted effect: beta4 plus a small Jensen term
    assert with_c["est"] == pytest.approx(0.08, abs=0.02)
    assert abs(without["est"] - 0.08) > 0.2            # the group's share effect (-0.6 x 0.55)


def test_monte_carlo_bias_small_with_control():
    ests = [est.h4_fit(_panel(seed=s), "emp", [0, 1, 2], [], controls=["ctrl_tech_share"])["est"]
            for s in range(40)]
    assert np.mean(ests) == pytest.approx(0.08, abs=0.01)


def test_aggregated_share_is_pooled_share():
    d = _panel(n=20)
    g = A.est.aggregate_units(d, [0, 1, 2], "_G")
    tech = (d.loc[[0, 1, 2], "ctrl_tech_share"] * d.loc[[0, 1, 2], "emp19"]).sum()
    assert g["ctrl_tech_share"] == pytest.approx(tech / d.loc[[0, 1, 2], "emp19"].sum())


def test_tech_share_from_rows():
    lay = {"members": {2019: {0: ["15-1256", "15-1251"], 1: ["11-1011"], 2: ["99-9999"]}}}
    nat = pd.DataFrame({"occ": ["15-1256", "15-1251", "11-1011"], "emp": [1000.0, 200.0, 500.0]})
    ind = pd.DataFrame({"naics": ["511200", "541500", "541500", "518200"],
                        "occ_code": ["15-1256", "15-1256", "15-1251", "11-1011"],
                        "tot_emp": ["100", "300", "**", "25"]})
    s = P.tech_share(lay, national=nat, industry=ind)
    assert s[0] == pytest.approx(400 / 1200) and s[1] == pytest.approx(25 / 500)
    assert np.isnan(s[2]) and s.attrs["not_released"] == 1
    with pytest.raises(ValueError):
        P.tech_share(lay, national=nat, industry=pd.concat([ind, ind.iloc[[0]]]))


def test_h4_tech_control_runs_with_placebos():
    d = _panel(n=120, seed=3)
    share = d.pop("ctrl_tech_share")
    share.iloc[50] = np.nan
    share.attrs["not_released"] = 2
    d.attrs.update({"dropped_emp_missing": [], "wage_missing": []})
    lay = {"years": (2013, 2019, 2025), "groups": {"software": [0, 1, 2], "data_scientists": [3],
                                                   "research_scientists": [4]}}
    c = A.cfg()
    c = {**c, "inference": {**c["inference"], "h4_random_sets": 40, "h4_min_employment": 5e4,
                            "match_ratio": 10.0}}
    r = A.h4_tech_control(d, lay, np.random.default_rng(1), c, {}, share, ("software",))
    assert r["dropped_no_share"] == [50] and r["not_released_cells"] == 2
    assert "p" in r["software"]["H4a"] and r["n_units"]["emp"] == 119


def _series(T0="2010Q1", T1="2026Q1", seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range(T0, T1, freq="Q")
    t = np.arange(len(idx))
    q = np.array([p.quarter for p in idx])
    y = 10 + 0.01 * t + 0.02 * (q == 2) - 0.01 * (q == 4) + rng.normal(0, 0.01, len(idx))
    y = y + shift * (idx >= pd.Period("2023Q1", "Q"))
    return pd.Series(y, index=idx)


def test_s5_p_agrees_with_interval():
    for seed, shift in ((0, 0.0), (1, 0.05), (2, -0.03)):
        r = est.s5_branches(_series(seed=seed, shift=shift), 0.05, fixedb_reps=4000)
        for br in ("ts", "rw"):
            lo, hi = r[br]["ci95"]
            assert (r[br]["p"] < 0.05) == (not lo <= 0 <= hi) or abs(r[br]["p"] - 0.05) < 0.003


def test_s5_ts_p_roughly_uniform_under_null():
    ps = [est.s5_branches(_series(seed=s), 0.05, fixedb_reps=4000)["ts"]["p"] for s in range(60)]
    assert 0.0 <= np.mean(np.array(ps) < 0.10) <= 0.25
