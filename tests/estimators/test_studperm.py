"""Paper 2, H1's p-value of record: the studentised permutation test (author decision 2026-11-05;
p2_estimators.permutation_p). Simulated data with known parameters only.

- the batched CR1 se equals binom_fit's (the fast form of the estimator of record), also with an
  extra regressor;
- the record's statistic equals the diagnosed `perm_t` of p2_permdiag on the same draws;
- size near 5% under the null on an exchangeable design AND on the heteroskedastic design that
  broke the raw permutation test (E varies less where the information sits, so the
  information-weighted variance of E is below its unweighted variance, as on the real layout:
  0.81 against 1.06); the raw test over-rejects there, the studentised one does not;
- power under an alternative.

Monte Carlo: 1,000 replications x 199 permutations per size cell (MCSE of a 5% rate 0.007; band
3-7%, about +-3 MCSE); about a minute in all on one core.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_permdiag as PD

warnings.filterwarnings("ignore", category=UserWarning)

REPS, PERMS = 1000, 199


def _design(seed: int, hetero: bool, G: int = 300):
    """Write-in counts n (the same in both samples) and exposure E. Exchangeable: n = 60 for every
    unit, E standard normal. hetero: n heavy-tailed, E with sd 0.7 in the top fifth of n (where
    most information sits) and 1.1 elsewhere."""
    rng = np.random.default_rng(seed)
    if not hetero:
        return np.full(G, 60.0), rng.normal(0, 1, G)
    n = np.exp(rng.normal(3.5, 1.2, G)).round() + 5
    sd = np.where(n > np.quantile(n, 0.8), 0.7, 1.1)
    return n, rng.normal(0, 1, G) * sd


def _wide(n, E, beta, rng, rate=0.15):
    a = rng.normal(0, 0.5, len(n))
    k0 = np.minimum(rng.poisson(n * rate * np.exp(a)), n)
    k1 = np.minimum(rng.poisson(n * rate * np.exp(a + beta * E)), n)
    return pd.DataFrame({"k0": k0, "n0": n, "k1": k1, "n1": n, "E": E,
                         "X2": np.log(n) - np.log(n).mean()})


def _rates(hetero: bool, beta: float, seed: int, reps: int = REPS):
    n, E = _design(seed, hetero)
    rng = np.random.default_rng(seed + 100)
    ps, pu = [], []
    for _ in range(reps):
        r = est.permutation_p(_wide(n, E, beta, rng), "E", rng, PERMS)
        ps.append(r["p"])
        pu.append(r["p_unstudentised"])
    return np.mean(np.array(ps) <= 0.05), np.mean(np.array(pu) <= 0.05)


def test_heteroskedastic_design_has_the_real_layout_property():
    n, E = _design(11, True)
    Ew = np.average(E, weights=n)
    assert np.average((E - Ew) ** 2, weights=n) / E.var() < 0.8


@pytest.mark.parametrize("extra", [[], ["X2"]])
def test_batched_cr1_se_equals_binom_fit(extra):
    n, E = _design(3, True)
    w = _wide(n, E, 0.1, np.random.default_rng(4))
    K = (w.k0 + w.k1).to_numpy(float)
    keep = K > 0
    d = w[keep]
    off = np.log(d.n1 / d.n0).to_numpy(float)
    X = d[["E", *extra]].to_numpy(float)
    f = est.binom_fit(K[keep], d.k1.to_numpy(float), off, X)
    c = est.binom_fit_batch(K[keep], d.k1.to_numpy(float), off, X)
    se = est.binom_cr1_se_batch(K[keep], d.k1.to_numpy(float), off, X, c)
    assert se[0] == pytest.approx(np.sqrt(f["vcov"][1, 1]), rel=1e-8)


def test_record_equals_diagnosed_perm_t():
    n, E = _design(5, True)
    w = _wide(n, E, 0.0, np.random.default_rng(6))
    r = est.permutation_p(w, "E", np.random.default_rng(7), PERMS)
    rng = np.random.default_rng(7)
    perms = np.stack([rng.permutation(w.E.to_numpy(float)) for _ in range(PERMS)])
    K = (w.k0 + w.k1).to_numpy(float)
    keep = K > 0
    d = w[keep]
    off = np.log(d.n1 / d.n0).to_numpy(float)
    Ek = d.E.to_numpy(float)
    b, se, _ = PD.fit_batch(K[keep], d.k1.to_numpy(float), off, Ek[None])
    pu, pt, _ = PD.perm_tests(K[keep], d.k1.to_numpy(float), off, Ek, perms[:, keep], 0.0,
                              se[0], b[0])
    assert r["p"] == pytest.approx(pt) and r["p_unstudentised"] == pytest.approx(pu)


def test_size_exchangeable_design():
    s, _ = _rates(False, 0.0, 21)
    assert 0.03 <= s <= 0.07


def test_size_heteroskedastic_design_raw_fails_studentised_holds():
    s, u = _rates(True, 0.0, 31)
    assert 0.03 <= s <= 0.07
    assert u >= 0.075             # the raw permutation over-rejects on this design


def test_power_under_alternative():
    s, _ = _rates(True, 0.10, 41, reps=300)
    assert s >= 0.70
