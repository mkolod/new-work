"""Paper 2 randomisation inference (preregistration/p2_new_work.md sections 6.3, 6.4, 7, 13 checks
2 and 4): the H1 permutation test, the H3 placebo-set test and its inversion, and H4's aggregated
long difference with placebo triples.

- permutation and placebo tests hold size under no effect (small Monte Carlo, loose band; the
  dry run measures size precisely);
- exact inversion equals grid inversion; placebo estimates do not move when the real group's
  counts move (the property the exact inversion relies on);
- the aggregated-unit code reproduces hand-computed group sums exactly (check 4), and the
  vectorised H4 equals the reference implementation.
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


def test_permutation_size(lay):
    rng = np.random.default_rng(1)
    ps = []
    for _ in range(80):
        out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, rng)
        w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
        ps.append(est.permutation_p(w, "E", rng, 199)["p"])
    ps = np.array(ps)
    assert 0.0 <= np.mean(ps <= 0.05) <= 0.15
    assert 0.3 < ps.mean() < 0.7


def test_permutation_power(lay):
    rng = np.random.default_rng(2)
    out = sim.h1_outcome(lay, 0.6, 0.0, 1.0, rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    assert est.permutation_p(w, "E", rng, 199)["p"] <= 0.01


def test_inversion_exact_equals_grid():
    rng = np.random.default_rng(3)
    plac = rng.normal(0, 0.4, 999)
    e = 0.37
    ex = est.ri_interval_exact(e, plac, 0.05)
    grid = np.linspace(-3, 3, 600001)
    gr = est.ri_interval_grid(e, plac, 0.05, grid)
    assert gr[0] == pytest.approx(ex[0], abs=2e-5) and gr[1] == pytest.approx(ex[1], abs=2e-5)
    assert est.ri_p(e, plac, ex[0] - 1e-3)["p"] <= 0.05 < est.ri_p(e, plac, ex[0] + 1e-3)["p"]


def test_placebos_unaffected_by_real_group(lay):
    rng = np.random.default_rng(4)
    out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    o = lay.occ
    donors = o[(o.S == 0) & (o.DS == 0) & (o.RS == 0)][["occ", "major"]]
    sets = est.placebo_sets(donors, "major", "15", 3, 100, np.random.default_rng(5))
    a = est.group_ri(w, "S", sets, ["E"], ["DS", "RS"])
    w2 = w.copy()
    w2.loc[w2.S == 1, "k1"] = w2.loc[w2.S == 1, "k1"] * 2 + 3
    b = est.group_ri(w2, "S", sets, ["E"], ["DS", "RS"])
    np.testing.assert_allclose(a["placebo"], b["placebo"], atol=1e-8)
    assert a["est"] != b["est"]
    # same-major-group sets are all combinations of the 15 donors in group 15
    n15 = (donors.major == "15").sum()
    assert len(sets) == n15 * (n15 - 1) * (n15 - 2) // 6 + 100


def test_group_ri_size(lay):
    rng = np.random.default_rng(6)
    o = lay.occ
    donors = o[(o.S == 0) & (o.DS == 0) & (o.RS == 0)][["occ", "major"]]
    ps = []
    for _ in range(60):
        out = sim.h1_outcome(lay, 0.0, 0.0, 3.0, rng)
        w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
        sets = est.placebo_sets(donors, "major", "15", 3, 300, rng)
        ps.append(est.group_ri(w, "S", sets, ["E"], ["DS", "RS"])["p"])
    assert np.mean(np.array(ps) <= 0.05) <= 0.15


# --------------------------------------------------------------------------- H4

@pytest.fixture(scope="module")
def lay4():
    return sim.h4_layout(4)


def test_aggregate_units_hand_sums():
    df = pd.DataFrame({"emp13": [10.0, 30.0, 60.0], "emp19": [20.0, 30.0, 50.0],
                       "emp25": [25.0, 35.0, 40.0], "emp21": [1.0, 1.0, 2.0],
                       "wage13": [1.0, 2.0, 3.0], "wage19": [2.0, 2.0, 4.0],
                       "wage25": [3.0, 1.0, 5.0], "E": [0.0, 1.0, 2.0],
                       "ctrl_tech": [0.1, 0.2, 0.4]}, index=["a", "b", "c"])
    g = est.aggregate_units(df, ["a", "b", "c"], "G")
    assert g.emp13 == 100 and g.emp19 == 100 and g.emp25 == 100 and g.emp21 == 4
    assert g.wage13 == pytest.approx((10 * 1 + 30 * 2 + 60 * 3) / 100)
    assert g.wage19 == pytest.approx((20 * 2 + 30 * 2 + 50 * 4) / 100)
    assert g.wage25 == pytest.approx((25 * 3 + 35 * 1 + 40 * 5) / 100)
    assert g.E == pytest.approx((0 + 1 + 4) / 4)
    assert g.ctrl_tech == pytest.approx((20 * 0.1 + 30 * 0.2 + 50 * 0.4) / 100)


@pytest.mark.parametrize("outcome", ["emp", "wage"])
def test_h4_fast_equals_reference(lay4, outcome):
    rng = np.random.default_rng(7)
    d = sim.h4_outcome(lay4, outcome, 0.05, rng)
    trip = est.donor_triples(d, lay4.exclude, 50_000, 60, rng)
    ref = est.h4_fit(d, outcome, lay4.group, trip, cpi=lay4.cpi)
    pos = {o: i for i, o in enumerate(d.index)}
    fast = est.h4_fast(d, outcome, lay4.group, np.array([[pos[x] for x in t] for t in trip]),
                       cpi=lay4.cpi)
    assert fast["est"] == pytest.approx(ref["est"], abs=1e-10)
    np.testing.assert_allclose(fast["placebo"], ref["placebo"], atol=1e-10)


def test_h4_recovers_beta_without_noise(lay4):
    lay = sim.h4_layout(4)
    lay.df["sd_e"] = 0.0
    lay.df["dlag_e"] = 0.04      # equal lags: aggregation is then linear up to O((b dE)^2)
    d = sim.h4_outcome(lay, "emp", 0.05, np.random.default_rng(8))
    pos = {o: i for i, o in enumerate(d.index)}
    trip = est.donor_triples(d, lay.exclude, 50_000, 50, np.random.default_rng(9))
    f = est.h4_fast(d, "emp", lay.group, np.array([[pos[x] for x in t] for t in trip]))
    assert f["est"] == pytest.approx(0.05, abs=2e-3)
    assert np.max(np.abs(f["placebo"])) < 2e-3


def test_h4_size(lay4):
    rng = np.random.default_rng(10)
    pos = None
    ps = []
    for _ in range(100):
        d = sim.h4_outcome(lay4, "emp", 0.0, rng)
        pos = pos or {o: i for i, o in enumerate(d.index)}
        trip = est.donor_triples(d, lay4.exclude, 50_000, 300, rng)
        f = est.h4_fast(d, "emp", lay4.group, np.array([[pos[x] for x in t] for t in trip]),
                        cpi=lay4.cpi)
        ps.append(f["p"])
    assert np.mean(np.array(ps) <= 0.05) <= 0.12


def test_placebo_set_counts():
    donors = pd.DataFrame({"occ": [f"x{i}" for i in range(12)],
                           "major": ["15"] * 6 + ["29"] * 6})
    s = est.placebo_sets(donors, "major", "15", 3, 50, np.random.default_rng(0))
    assert len(s) == 20 + 50 and len(set(s[:20])) == 20
    assert all(len(set(t)) == 3 for t in s)


def test_h4_without_exposure_and_single_occupation(lay4):
    """Robustness 9 (no exposure term) and S6 (one occupation, placebo single donors): the
    vectorised and reference paths agree."""
    rng = np.random.default_rng(11)
    d = sim.h4_outcome(lay4, "emp", 0.0, rng)
    pos = {o: i for i, o in enumerate(d.index)}
    trip = est.donor_triples(d, lay4.exclude, 50_000, 40, rng)
    T = np.array([[pos[x] for x in t] for t in trip])
    a = est.h4_fast(d, "emp", lay4.group, T, cpi=lay4.cpi, exposure=False)
    b = est.h4_fit(d, "emp", lay4.group, trip, cpi=lay4.cpi, exposure=False)
    assert a["est"] == pytest.approx(b["est"], abs=1e-10)
    np.testing.assert_allclose(a["placebo"], b["placebo"], atol=1e-10)
    singles = est.donor_triples(d, lay4.exclude, 50_000, 40, rng, size=1)
    one = lay4.exclude[3:4]                                   # the simulated data scientists
    a = est.h4_fast(d, "emp", one, np.array([[pos[x] for x in t] for t in singles]),
                    cpi=lay4.cpi)
    b = est.h4_fit(d, "emp", one, singles, cpi=lay4.cpi)
    assert a["est"] == pytest.approx(b["est"], abs=1e-10)
    np.testing.assert_allclose(a["placebo"], b["placebo"], atol=1e-10)


def test_group_ri_single_occupation(lay):
    """S6: data scientists as their own group, placebo single occupations."""
    rng = np.random.default_rng(12)
    lay2 = sim.h1_layout(2, "large")
    lay2.occ.loc[lay2.occ.DS == 1, "a"] += 2.0       # enough titles to avoid separation
    out = sim.h1_outcome(lay2, 0.0, 0.0, 1.0, rng)
    w = sim.h1_wide(lay2, out["k19"], lay2.n[2019], out["k24"], lay2.n[2024])
    o = lay2.occ
    donors = o[(o.S == 0) & (o.DS == 0) & (o.RS == 0)][["occ", "major"]]
    sets = est.placebo_sets(donors, "major", "15", 1, 200, rng)
    r = est.group_ri(w, "DS", sets, ["E"], ["S", "RS"])
    assert np.isfinite(r["est"]) and r["n_placebo"] > 50
    assert r["n_placebo"] + r["n_separated"] <= len(sets)
    assert 0 <= r["p"] <= 1


def test_additions_on_exposure():
    rng = np.random.default_rng(13)
    n = 400
    E = rng.normal(size=n)
    base = rng.integers(5, 200, n)
    added = rng.poisson(base * 0.05 * np.exp(0.3 * E))
    r = est.additions_on_exposure(pd.DataFrame({"added": added, "E": E, "n_old": base}))
    assert r["est"] == pytest.approx(0.3, abs=3 * r["se"])
