"""Paper 2, H2 (preregistration/p2_new_work.md sections 6.2, 13 check 3): the within-occupation gap
theta with CR3 by occupation, on simulated ratings with known theta.

- within_gap equals pyfixest feols CRV3 (estimate, se) and CRV1;
- the simulation's planted true-label theta is hit exactly and the rated theta is kappa x theta;
- theta is recovered and the interval covers in a small Monte Carlo (the dry run measures
  coverage precisely).
"""
import numpy as np
import pandas as pd
import pyfixest as pf
import pytest

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim


def _data(seed=1, G=60):
    rng = np.random.default_rng(seed)
    m = 1 + rng.poisson(1.5, G)
    occ_new = np.repeat(np.arange(G), m)
    occ = np.concatenate([occ_new, np.repeat(occ_new, 2)])
    new = np.concatenate([np.ones(len(occ_new)), np.zeros(2 * len(occ_new))])
    g = rng.normal(0, 0.2, G)
    het = rng.normal(0, 0.05, G)
    y = g[occ] + (-0.1 + het[occ]) * new + rng.normal(0, 0.3, len(occ))
    return y, new, occ


def test_equals_pyfixest_cr3_and_cr1():
    y, new, occ = _data()
    f = est.within_gap(y, new, occ)
    d = pd.DataFrame({"x": y, "is_new": new, "occ": occ})
    ref = est.within_gap_pyfixest(d)
    assert f["est"] == pytest.approx(ref["est"], abs=1e-12)
    assert f["se"] == pytest.approx(ref["se"], rel=1e-8)
    assert f["p"] == pytest.approx(ref["p"], rel=1e-6)
    m1 = pf.feols("x ~ is_new | occ", data=d, vcov={"CRV1": "occ"})
    assert f["se_cr1"] == pytest.approx(float(m1.tidy().loc["is_new", "Std. Error"]), rel=1e-8)


def test_singleton_occupations_drop():
    y, new, occ = _data(2)
    y2 = np.concatenate([y, [0.9, 0.1]])
    new2 = np.concatenate([new, [0.0, 0.0]])          # an occupation with comparators only
    occ2 = np.concatenate([occ, [999, 999]])
    a, b = est.within_gap(y, new, occ), est.within_gap(y2, new2, occ2)
    assert a["est"] == pytest.approx(b["est"]) and a["G"] == b["G"]


def test_truth_and_rated_scale():
    lay = sim.h2_layout(300)
    for th in (-0.2, -0.05, 0.0, 0.1):
        s = sim.h2_shift_for(lay, th)
        assert sim.h2_truth(lay, s, True) == pytest.approx(th, abs=1e-9)
    s = sim.h2_shift_for(lay, -0.10)
    rng = np.random.default_rng(3)
    ests = []
    for _ in range(300):
        o = sim.h2_outcome(lay, s, 0.6, rng)
        y, new, occ = sim.h2_arrays(lay, o, True)
        ests.append(est.within_gap(y, new, occ)["est"])
    ests = np.array(ests)
    assert ests.mean() == pytest.approx(0.6 * -0.10, abs=3 * ests.std() / np.sqrt(300))


def test_coverage_small_mc():
    lay = sim.h2_layout(300)
    s = sim.h2_shift_for(lay, 0.10)
    truth = 0.8 * sim.h2_truth(lay, s, True)
    rng = np.random.default_rng(4)
    cov = []
    for _ in range(200):
        o = sim.h2_outcome(lay, s, 0.8, rng)
        f = est.within_gap(*sim.h2_arrays(lay, o, True))
        cov.append(f["ci95"][0] <= truth <= f["ci95"][1])
    assert 0.88 <= np.mean(cov) <= 0.99


def test_layout_moments():
    """The latent model reproduces section 0.2's exposure moments (mean 0.30, occupation sd 0.21,
    share E1/E2 0.47) up to sampling error of 4,000 occupations."""
    rng = np.random.default_rng(5)
    g = rng.normal(0, sim.SIG_G, 4000)
    u = g[:, None] + rng.standard_normal((4000, 30))
    s = np.where(u < sim.C1, 0.0, np.where(u < sim.C2, 0.5, 1.0))
    assert s.mean() == pytest.approx(0.30, abs=0.01)
    assert s.mean(1).std() == pytest.approx(0.21, abs=0.01)
    assert (s > 0).mean() == pytest.approx(0.47, abs=0.015)
