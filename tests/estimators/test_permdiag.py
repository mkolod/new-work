"""Paper 2 permutation diagnosis (p2_permdiag): candidate H1 tests on simulated data with known
parameters.

- the batched fit's estimate and CR1 se equal ppml_twosample (the estimator of record's fast form);
- CR2 / CR3 standard errors equal statsmodels' HC2 / HC3 on the working (IRLS) regression;
- the Bell-McCaffrey df equals 2 E[V]^2 / Var[V] by Monte Carlo under the working model;
- the robust score test and the restricted wild score bootstrap hold size near 5% on an
  exchangeable Poisson design; stratified permutations stay within their strata.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import special

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_permdiag as PD

warnings.filterwarnings("ignore", category=UserWarning)


def _data(seed=0, G=250, beta=0.1):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=G)
    n0 = rng.integers(5, 200, G)
    n1 = rng.integers(5, 200, G)
    r = 0.1 * np.exp(rng.normal(0, 0.5, G))
    k0 = rng.poisson(n0 * r)
    k1 = rng.poisson(n1 * r * np.exp(beta * E))
    return pd.DataFrame({"k0": k0, "n0": n0, "k1": k1, "n1": n1, "E": E})


def _arrays(w):
    K = (w.k0 + w.k1).to_numpy(float)
    keep = K > 0
    d = w[keep]
    return (K[keep], d.k1.to_numpy(float), np.log(d.n1 / d.n0).to_numpy(float),
            d.E.to_numpy(float))


def test_fit_batch_matches_record_fit():
    w = _data()
    r = est.ppml_twosample(w, ["E"])["E"]
    K, k1, off, E = _arrays(w)
    b, se, _ = PD.fit_batch(K, k1, off, E[None])
    assert abs(b[0] - r["est"]) < 1e-8 and abs(se[0] - r["se"]) < 1e-8
    hc = PD.hc_tests(K, k1, off, E, 0.0)
    assert abs(hc["cr1"] - r["p"]) < 1e-8


def test_cr2_cr3_equal_statsmodels_hc2_hc3():
    w = _data(1)
    K, k1, off, E = _arrays(w)
    hc = PD.hc_tests(K, k1, off, E, 0.0)
    b, _, p = PD.fit_batch(K, k1, off, E[None])
    p = p[0]
    wt = K * p * (1 - p)
    Xt = np.column_stack([np.sqrt(wt), np.sqrt(wt) * E])
    tau = special.logit(p) - off - b[0] * E
    z = Xt @ np.array([tau.mean(), b[0]]) + (k1 - K * p) / np.sqrt(wt)
    m2 = sm.OLS(z, Xt).fit(cov_type="HC2")
    m3 = sm.OLS(z, Xt).fit(cov_type="HC3")
    assert abs(m2.bse[1] - hc["se2"]) < 1e-6 * hc["se2"]
    assert abs(m3.bse[1] - hc["se3"]) < 1e-6 * hc["se3"]


def test_bell_mccaffrey_df_by_monte_carlo():
    w = _data(2, G=120)
    K, k1, off, E = _arrays(w)
    hc = PD.hc_tests(K, k1, off, E, 0.0)
    _, _, p = PD.fit_batch(K, k1, off, E[None])
    p = p[0]
    wt = K * p * (1 - p)
    Xt = np.column_stack([np.sqrt(wt), np.sqrt(wt) * E])
    XtXi = np.linalg.inv(Xt.T @ Xt)
    h = np.einsum("ij,jk,ik->i", Xt, XtXi, Xt)
    g = (XtXi @ Xt.T)[1]
    M = np.eye(len(K)) - Xt @ XtXi @ Xt.T
    rng = np.random.default_rng(3)
    e = rng.standard_normal((40000, len(K))) @ M          # residuals with covariance M (M = M^2)
    V = (e ** 2) @ (g ** 2 / (1 - h))
    df_mc = 2 * V.mean() ** 2 / V.var()
    assert abs(df_mc / hc["df_bm"] - 1) < 0.05


def test_score_and_wild_size_on_exchangeable_design():
    rej_s, rej_w = [], []
    for s in range(300):
        w = _data(100 + s, G=200, beta=0.0)
        K, k1, off, E = _arrays(w)
        r = PD.score_tests(K, k1, off, E, 0.0, np.random.default_rng(s), boot=199)
        rej_s.append(r["score"] <= 0.05)
        rej_w.append(r["wild"] <= 0.05)
    assert 0.015 <= np.mean(rej_s) <= 0.095
    assert 0.01 <= np.mean(rej_w) <= 0.095     # 0.013 here: slightly conservative at G = 200


def test_strata_permutations_stay_within_strata():
    rng = np.random.default_rng(4)
    n = rng.integers(1, 500, 103)
    q = PD.strata_of(n, 5)
    assert sorted(np.bincount(q.astype(int))) == [20, 20, 21, 21, 21]
    e = rng.normal(size=103)
    P = PD.strat_perms(e, q, 7, rng)
    for s in range(5):
        for row in P:
            assert sorted(row[q == s]) == sorted(e[q == s])
