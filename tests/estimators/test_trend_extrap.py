"""Paper 2, S5 (preregistration/p2_new_work.md sections 8, 10.5, 13 check 5): both extrapolation
branches with HAC intervals and fixed-b critical values, the ADF/KPSS pretest, and the ES rule
3a(4) "does the pretest matter" classification; plus the reporting helpers of sections 2, 7, 11,
12 and 15.
"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from ailabor.analysis import p1_rates
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim


def test_hac_equals_statsmodels():
    rng = np.random.default_rng(0)
    T = 60
    X = sm.add_constant(np.column_stack([np.arange(T), rng.normal(size=T)]))
    y = X @ [1, 0.1, 0.5] + np.convolve(rng.normal(size=T + 3), [1, .6, .3, .1], "valid")
    L = 6
    b, se = est.hac_ols(X, y, S=L + 1, col=2)
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False})
    assert b == pytest.approx(ref.params[2])
    assert se == pytest.approx(ref.bse[2], rel=1e-10)


def _key(T=40, post_from=28):
    t = np.arange(T, dtype=float)
    q = (np.arange(T) % 4 + 1).astype(np.int64)
    post = np.arange(T) >= post_from
    return (t.tobytes(), q.tobytes(), post.tobytes())


def test_fixedb_cv_behaves():
    k = _key()
    small = est.fixedb_cv_design(k, 1.0, 0.95, reps=4000)
    big = est.fixedb_cv_design(k, 8.0, 0.95, reps=4000)
    assert 1.9 < small < 2.3          # bandwidth 1: White se, close to a t quantile
    assert big > small + 0.3          # fixed-b values grow with b = S / T


def test_branches_recover_break_without_noise():
    idx = pd.period_range("2010Q1", "2026Q2", freq="Q")
    q = np.array([p.quarter for p in idx])
    seas = np.array([0.0, 0.01, 0.005, -0.004])[q - 1]
    post = idx >= pd.Period("2023Q1", "Q")
    # trend-stationary: line + seasonals + break; both branches recover it exactly
    y = pd.Series(1.0 + 0.004 * np.arange(len(idx)) + seas + 0.07 * post, index=idx)
    y.iloc[1::7] += 1e-9                      # avoid an exactly singular HAC
    r = est.s5_branches(y, 0.05, fixedb_reps=500)
    assert r["ts"]["est"] == pytest.approx(0.07, abs=1e-6)
    assert r["rw"]["est"] == pytest.approx(0.07, abs=1e-6)
    # author decision 2026-11-01 (3a): both branches always, no pretest headline
    assert "headline" not in r and "headline_est" not in r
    assert r["pretest"]["branch"] in ("ts", "rw") and "classification" in r["matters"]


def test_pretest_picks_branch():
    rng = np.random.default_rng(1)
    picks = {"ts": [], "rw": []}
    for dgp, lst in picks.items():
        for _ in range(30):
            y = sim.s5_series(dgp, 0.0, rng)
            pre = y[(y.index >= pd.Period("2010Q1", "Q")) & (y.index <= pd.Period("2019Q4", "Q"))]
            lst.append(est.pretest_branch(pre.to_numpy())["branch"])
    assert np.mean(np.array(picks["rw"]) == "rw") > 0.7
    assert np.mean(np.array(picks["ts"]) == "ts") > 0.2      # low power with 40 points, stated


def test_s5_coverage_small_mc():
    rng = np.random.default_rng(2)
    cov = {"ts": [], "rw": []}
    for dgp, lst in cov.items():
        for _ in range(60):
            r = est.s5_branches(sim.s5_series(dgp, 0.05, rng), 0.05, fixedb_reps=2000)
            lo, hi = r[dgp]["ci95"]
            lst.append(lo <= 0.05 <= hi)
    assert np.mean(cov["ts"]) >= 0.8 and np.mean(cov["rw"]) >= 0.8


@pytest.mark.parametrize("a,b,cls", [
    ({"est": 0.02, "ci": (-0.01, 0.05)}, {"est": 0.03, "ci": (0.001, 0.059)}, "matters"),
    ({"est": 0.02, "ci": (-0.01, 0.05)}, {"est": 0.03, "ci": (0.0, 0.06)}, "does not matter"),
    ({"est": 0.02, "ci": (-0.01, 0.04)}, {"est": 0.025, "ci": (-0.005, 0.045)},
     "does not matter"),
    ({"est": 0.01, "ci": (-0.02, 0.04)}, {"est": -0.01, "ci": (-0.04, 0.02)},
     "does not matter"),                                       # flip inside the margin
    ({"est": 0.02, "ci": (-0.02, 0.06)}, {"est": 0.09, "ci": (0.05, 0.13)}, "matters"),
    ({"est": 0.02, "ci": None}, {"est": 0.02, "ci": (0, 0.1)}, "unclassified"),
])
def test_pretest_matters_hand_cases(a, b, cls):
    assert est.pretest_matters(a, b, 0.05)["classification"] == cls


def test_pretest_matters_equals_p1():
    rng = np.random.default_rng(3)
    for _ in range(500):
        e = rng.normal(0, 0.05, 2)
        h = rng.uniform(0.005, 0.08, 2)
        a = {"est": e[0], "ci": (e[0] - h[0], e[0] + h[0])}
        b = {"est": e[1], "ci": (e[1] - h[1], e[1] + h[1])}
        assert est.pretest_matters(a, b, 0.05) == p1_rates.pretest_matters(a, b, 0.05)


# --------------------------------------------------------------------------- reporting


def test_holm_bh_match_statsmodels():
    rng = np.random.default_rng(4)
    for _ in range(50):
        p = rng.uniform(0, 0.2, rng.integers(2, 8))
        np.testing.assert_allclose(est.holm(p), multipletests(p, method="holm")[1])
        np.testing.assert_allclose(est.bh(p), multipletests(p, method="fdr_bh")[1])


def test_labels():
    assert est.label(0.01, (0.05, 0.4), 0.223) == "detected"
    assert est.label(0.30, (-0.1, 0.1), 0.223) == "no difference of practical size"
    assert est.label(0.30, (-0.3, 0.1), 0.223) == "inconclusive"
    assert est.label(0.08, (-0.3, 0.1), 0.223, secondary=True) == "detected"


def test_mde_and_looks():
    assert est.mde(0.05) == pytest.approx((1.959964 + 0.841621) * 0.05, rel=1e-5)
    assert est.mde(0.05, df=10) > est.mde(0.05)
    assert est.look_alpha(2) == 0.025


def test_section_11_translations():
    assert est.h2_shelter(-0.10) == pytest.approx(31.7, abs=0.1)     # "31st percentile"
    d = est.h4_dollars(1_706_910, 116_200, 0.05, 0.0)
    assert d["jobs"] == pytest.approx(1_706_910 * (np.exp(0.05) - 1))
    assert d["jobs"] == pytest.approx(87_500, rel=0.01)              # "about 85,000 jobs"
    w = est.h4_dollars(1_706_910, 116_200, 0.0, 0.03)["wage_bill"]
    assert w == pytest.approx(6.0e9, rel=0.03)                       # "about $6.0 billion"
    j = est.j1_jobs(np.array([100.0, 200.0]), np.array([0.1, 0.2]), np.array([-1.0, 1.0]),
                    0.0, 0.01)
    assert j[0]["jobs"] == 0.0
    j = est.j1_jobs(np.array([100.0]), np.array([0.1]), np.array([1.0]), 0.2, 1e-9,
                    wage=np.array([50.0]))
    assert j[0]["jobs"] == pytest.approx(10 * (1 - np.exp(-0.2)))
    assert j[0]["wage_bill"] == pytest.approx(500 * (1 - np.exp(-0.2)))
    assert est.h3_jobs(1000, 0.02, np.log(1.25)) == pytest.approx(5.0)


def test_margin_position():
    assert est.margin_position((0.01, 0.04), 0.05) == {"excludes_zero": "+", "inside": True,
                                                       "beyond": "none"}
    assert est.margin_position((-0.2, -0.06), 0.05)["beyond"] == "-"
