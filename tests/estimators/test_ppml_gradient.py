"""Paper 2, H1 and H3 (preregistration/p2_new_work.md sections 6.1, 6.3, 8): occupation x sample
PPML with a known exposure gradient beta_1 and software term beta_3, on simulated counts.

- the fast binomial form equals pyfixest fepois (estimate and CR1 se);
- known beta_1, beta_3 and tercile level effects are recovered;
- separated groups give NaN, not a number;
- the 2009 crosswalk allocation preserves counts and its Rubin combination reduces to the single
  fit when the crosswalk is one-to-one; the relative-magnitude widening and wording gate follow
  section 8.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim

warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="module")
def lay():
    return sim.h1_layout(2, "large")


@pytest.mark.parametrize("terms", [["E"], ["E", "S"]])
def test_fast_form_equals_fepois(lay, terms):
    rng = np.random.default_rng(3)
    out = sim.h1_outcome(lay, 0.2, 0.3, 3.0, rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    fast = est.ppml_twosample(w, terms)
    ref = est.ppml_fepois(sim.h1_long(lay, out), terms, 2024)
    for t in terms:
        assert fast[t]["est"] == pytest.approx(ref[t]["est"], abs=1e-8)
        assert fast[t]["se"] == pytest.approx(ref[t]["se"], rel=1e-6)
        assert fast[t]["p"] == pytest.approx(ref[t]["p"], rel=1e-4)
        assert fast[t]["ci95"][0] == pytest.approx(ref[t]["ci95"][0], abs=1e-6)


def test_batch_equals_single(lay):
    rng = np.random.default_rng(4)
    out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    K = (w.k0 + w.k1).to_numpy(float)
    m = K > 0
    off = np.log(w.n1 / w.n0).to_numpy()[m]
    X = w[["E", "S"]].to_numpy()[m]
    one = est.binom_fit(K[m], w.k1.to_numpy(float)[m], off, X)["coef"]
    many = est.binom_fit_batch(K[m], w.k1.to_numpy(float)[m], off, np.stack([X, X]))
    np.testing.assert_allclose(many, np.stack([one, one]), atol=1e-9)


def test_recovers_known_gradient():
    """Poisson counts with large rates: mean estimate over 40 draws within 3 Monte Carlo se of
    the planted values."""
    lay = sim.h1_layout(5, "large")
    lay.base_rate *= 4                        # many new titles (rates stay below 1)
    rng = np.random.default_rng(6)
    b1s, b3s = [], []
    for _ in range(40):
        out = sim.h1_outcome(lay, 0.223, -0.5, 1.0, rng)
        w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
        r = est.ppml_twosample(w, ["E", "S", "DS", "RS"])
        b1s.append(r["E"]["est"])
        b3s.append(r["S"]["est"])
    for v, true in ((np.array(b1s), 0.223), (np.array(b3s), -0.5)):
        assert abs(v.mean() - true) < 3 * v.std(ddof=1) / np.sqrt(len(v)) + 1e-3


def test_separated_group_is_nan(lay):
    rng = np.random.default_rng(7)
    out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, rng)
    k24 = out["k24"].copy()
    k24[lay.occ.S.to_numpy() == 1] = 0        # no software new title in 2024: separation
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], k24, lay.n[2024])
    r = est.ppml_twosample(w, ["E", "S"])
    assert np.isnan(r["S"]["est"]) and "S" in r["separated"]
    assert np.isfinite(r["E"]["est"])


def test_level_by_tercile_recovers_steps():
    lay = sim.h1_layout(8, "large")
    lay.base_rate *= 4
    o = lay.occ
    q = np.quantile(o.E, [1 / 3, 2 / 3])
    step = np.where(o.E > q[1], 0.3, np.where(o.E > q[0], 0.1, 0.0))
    rng = np.random.default_rng(9)
    ests = []
    for _ in range(20):
        r = lay.base_rate * np.exp(o.a.to_numpy())
        k19 = rng.poisson(lay.n[2019] * r)
        k24 = rng.poisson(lay.n[2024] * r * np.exp(step))
        w = sim.h1_wide(lay, k19, lay.n[2019], k24, lay.n[2024])
        t = est.level_by_tercile(w)
        ests.append([t["T2"]["est"], t["T3"]["est"]])
    m = np.mean(ests, axis=0)
    assert m[0] == pytest.approx(0.1, abs=0.03) and m[1] == pytest.approx(0.3, abs=0.03)


def test_allocator(lay):
    rng = np.random.default_rng(10)
    out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, rng)
    al = est.Allocator(lay.xwalk, lay.occ.occ)
    d = al.draw(out["c09"], rng)
    assert d.k.sum() == out["c09"].k.sum() and d.n.sum() == out["c09"].n.sum()
    assert (d.k <= d.n).all()
    # one-to-one codes are exact
    single = lay.xwalk.groupby("code02").occ.transform("size") == 1
    occ1 = lay.xwalk.loc[single, ["code02", "occ"]]
    m = occ1.merge(out["c09"], on="code02").set_index("occ")
    dd = d.set_index("occ").loc[m.index]
    np.testing.assert_array_equal(dd.k.to_numpy(), m.k.to_numpy())
    # expected allocation = counts x shares
    e = al.expected(out["c09"]).set_index("occ")
    x = lay.xwalk.merge(out["c09"], on="code02")
    np.testing.assert_allclose(e.loc[x.occ, "n"].to_numpy(),
                               (x.n * x.share).groupby(x.occ).transform("sum").to_numpy())
    # the reference (DataFrame) path gives the same expected allocation
    ref = est.allocate_2009(out["c09"], lay.xwalk, None).set_index("occ")
    np.testing.assert_allclose(ref.loc[e.index, "k"], e.k)


def test_pretrend_one_to_one_reduces_to_single_fit(lay):
    rng = np.random.default_rng(11)
    out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, rng)
    k09 = rng.poisson(lay.n[2009] * lay.base_rate * np.exp(lay.occ.a.to_numpy()))
    w = sim.h1_wide(lay, k09, lay.n[2009], out["k19"], lay.n[2019])
    pre = est.pretrend([w, w.copy(), w.copy()])
    single = est.ppml_twosample(w, ["E"])["E"]
    assert pre["between_sd"] == 0.0
    assert pre["est"] == pytest.approx(single["est"] * 0.5)
    assert pre["se"] == pytest.approx(single["se"] * 0.5)


def test_rubin_adds_between_variance():
    a = pd.DataFrame({"k0": [5, 9, 3, 7], "n0": [100] * 4, "k1": [6, 8, 4, 9], "n1": [100] * 4,
                      "E": [-1.0, 0.0, 0.5, 1.2]})
    b = a.assign(k0=[7, 8, 3, 6])
    r = est.pretrend([a, b])
    fa, fb = est.ppml_twosample(a, ["E"])["E"], est.ppml_twosample(b, ["E"])["E"]
    var = (fa["se"] ** 2 + fb["se"] ** 2) / 2 + 1.5 * np.var([fa["est"], fb["est"]], ddof=1)
    assert r["se"] == pytest.approx(np.sqrt(var) * 0.5)


def test_rr_widen_and_gate():
    assert est.rr_widen((0.1, 0.3), -0.05, 2.0) == pytest.approx((0.0, 0.4))
    assert est.wording_gate({"est": 0.2, "p": 0.01}, (0.1, 0.3)) == "descriptive"
    assert est.wording_gate({"est": 0.05, "p": 0.01}, (0.1, 0.3)) == "causal"
    assert est.wording_gate({"est": 0.2, "p": 0.20}, (0.1, 0.3)) == "causal"


def test_standardise_weighted():
    rng = np.random.default_rng(1)
    e, w = rng.normal(size=50), rng.uniform(1, 9, 50)
    z = est.standardise(e, w)
    assert np.average(z, weights=w) == pytest.approx(0, abs=1e-12)
    assert np.average(z ** 2, weights=w) == pytest.approx(1)


def test_newton_safeguard_one_member_set_extreme_offset():
    """Bug fix 2026-10-31 (docs/decisions.md): undamped Newton diverged (singular Hessian) for a
    one-occupation placebo set whose offset is far from the rest, although the MLE is finite (the
    set's fitted share equals k1 / K). With step-halving both fits reach it."""
    from scipy.special import expit
    rng = np.random.default_rng(0)
    G = 50
    K = rng.integers(5, 60, G).astype(float)
    k1 = np.round(K * 0.5)
    off = rng.normal(0, 0.3, G)
    x = np.zeros(G)
    x[0], K[0], k1[0], off[0] = 1.0, 4.0, 1.0, 3.0
    b = est.binom_fit_batch(K, k1, off, x[:, None])[0]
    assert abs(expit(off[0] + b[0] + b[1]) - 0.25) < 1e-10
    one = est.binom_fit(K, k1, off, x[:, None])["coef"]
    assert np.allclose(one, b, atol=1e-8)
