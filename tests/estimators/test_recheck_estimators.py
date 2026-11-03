"""Paper 2 re-check estimators (author decisions 2026-11-01; dryrun/DESIGN.md section 10), on
simulated data with known parameters:

- count-matched H3 placebo sets and size-matched H4 donor triples: every set lies in the window,
  same-major sets are exactly the qualifying combinations, random sets are uniform over the
  qualifying sets, and the H3 sets do not move when the real group's 2024 counts move (so the
  interval still inverts exactly);
- the H4 aggregation (Jensen) term J_g: zero in the closed-form cases, equal to a Monte Carlo of the
  aggregate, and the H4 estimate's mean is beta4 + J_g (not beta4) when members are heterogeneous.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim

warnings.filterwarnings("ignore", category=UserWarning)


def _donors():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"occ": [f"x{i:02d}" for i in range(10)],
                         "major": ["15"] * 5 + ["29"] * 5,
                         "k19": rng.integers(0, 12, 10)})


def test_matched_sets_window_and_same_major():
    d = _donors()
    target = 12.0
    sets, info = est.placebo_sets_matched(d, "major", "15", 3, 3000, np.random.default_rng(1),
                                          "k19", target, 2.0)
    w = d.set_index("occ").k19
    assert all(target / 2 <= w[list(s)].sum() <= target * 2 for s in sets)
    same = [c for c in itertools.combinations(sorted(d.occ[d.major == "15"]), 3)
            if 6 <= w[list(c)].sum() <= 24]
    assert sets[:info["n_same"]] == same
    assert info["n_random"] == 3000 and len(sets) == len(same) + 3000
    assert all(len(set(s)) == 3 for s in sets)


def test_matched_random_sets_uniform():
    d = _donors()
    w = d.set_index("occ").k19
    qual = [c for c in itertools.combinations(sorted(d.occ), 3) if 6 <= w[list(c)].sum() <= 24]
    sets, _ = est._matched_random_sets(d.occ.to_numpy(), d.k19.to_numpy(float), 6, 24, 40_000,
                                       np.random.default_rng(2))
    cnt = pd.Series(sets).value_counts()
    assert set(cnt.index) == set(qual)
    exp = 40_000 / len(qual)
    chi2 = float(((cnt - exp) ** 2 / exp).sum())
    from scipy import stats
    assert stats.chi2.sf(chi2, len(qual) - 1) > 0.001


def test_matched_h3_sets_ignore_2024_counts():
    """The window uses the 2019 count only, so changing the real group's 2024 counts (a planted
    beta3) leaves the placebo sets and the placebo estimates unchanged."""
    lay = sim.h1_layout(2, "large")
    out = sim.h1_outcome(lay, 0.0, 0.0, 1.0, np.random.default_rng(3))
    o = lay.occ
    donors = o[(o.S == 0) & (o.DS == 0) & (o.RS == 0)][["occ", "major"]]
    k19 = pd.Series(out["k19"], index=o.occ.to_numpy())
    don = donors.assign(k19=k19.loc[donors.occ].to_numpy())
    tgt = float(out["k19"][o.S.to_numpy() == 1].sum())
    res = []
    for bump in (0, 25):
        k24 = out["k24"].copy()
        k24[o.S.to_numpy() == 1] += bump
        w = sim.h1_wide(lay, out["k19"], lay.n[2019], k24, lay.n[2024])
        sets, _ = est.placebo_sets_matched(don, "major", "15", 3, 300,
                                           np.random.default_rng(4), "k19", tgt)
        res.append((sets, est.group_ri(w, "S", sets, ["E"], ["DS", "RS"])))
    assert res[0][0] == res[1][0]
    np.testing.assert_allclose(res[0][1]["placebo"], res[1][1]["placebo"], atol=1e-10)
    assert res[1][1]["est"] > res[0][1]["est"]


def test_matched_triples_window():
    lay = sim.h4_layout(4)
    d = sim.h4_outcome(lay, "emp", 0.0, np.random.default_rng(5))
    G = float(d.loc[lay.group, "emp19"].sum())
    tr, info = est.donor_triples_matched(d, lay.exclude, 50_000, 500, np.random.default_rng(6),
                                         G)
    assert info["n_found"] == 500
    for t in tr:
        assert G / 2 <= d.loc[list(t), "emp19"].sum() <= 2 * G
        assert not set(t) & set(lay.exclude) and (d.loc[list(t), "emp19"] >= 50_000).all()


def test_aggregation_term_closed_forms():
    lay = sim.h4_layout(4, sd_emp=0.2)
    # one member: the aggregate is the member, J = 0
    assert sim.h4_aggregation_term(lay, "emp", group=[lay.group[1]])["J"] == pytest.approx(
        0.0, abs=1e-12)
    # no noise and equal lags: J reduces to the exposure part, b (sum s E - E_g), tiny
    lay.df["sd_e"] = 0.0
    lay.df["dlag_e"] = 0.04
    r = sim.h4_aggregation_term(lay, "emp")
    assert abs(r["J"]) < 1e-3 and r["noise"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("outcome,sd", [("emp", 0.2), ("wage", 0.1)])
def test_aggregation_term_equals_monte_carlo(outcome, sd):
    lay = sim.h4_layout(4, sd_emp=sd if outcome == "emp" else 0.1,
                        sd_wage=sd if outcome == "wage" else 0.05)
    J = sim.h4_aggregation_term(lay, outcome)["J"]
    rng = np.random.default_rng(7)
    vals = []
    for _ in range(4000):
        d = sim.h4_outcome(lay, outcome, 0.0, rng)
        ld = est.long_differences(est.aggregate_units(d, lay.group, "g").to_frame().T.astype(float),
                                  outcome, cpi=lay.cpi)
        C = sim.H4_COEF
        vals.append(float(ld.dy.iloc[0] - (C["a"] + C["b"] * ld.E.iloc[0]
                                           + C["c"] * ld.dy_lag.iloc[0])))
    m, se = np.mean(vals), np.std(vals, ddof=1) / np.sqrt(len(vals))
    assert abs(m - J) < 4 * se


def test_h4_estimate_targets_beta_plus_J():
    """Known parameters: with heterogeneous members (sd 0.2 layout), the H4 estimate's mean is
    beta4 + J_g, and J_g is far from 0 relative to the Monte Carlo error."""
    lay = sim.h4_layout(4, sd_emp=0.2)
    J = sim.h4_aggregation_term(lay, "emp")["J"]
    rng = np.random.default_rng(8)
    pos = None
    b = []
    for _ in range(3000):
        d = sim.h4_outcome(lay, "emp", 0.05, rng)
        pos = pos or {o: i for i, o in enumerate(d.index)}
        trip = np.array([[pos[x] for x in t] for t in
                         est.donor_triples(d, lay.exclude, 50_000, 5, rng)])
        b.append(est.h4_fast(d, "emp", lay.group, trip)["est"])
    m, se = np.mean(b), np.std(b, ddof=1) / np.sqrt(len(b))
    assert abs(m - (0.05 + J)) < 4 * se
    assert abs(J) > 4 * se
