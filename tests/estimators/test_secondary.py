"""Paper 2 secondary analyses and rater bookkeeping (preregistration/p2_new_work.md sections 4.4,
4.5, 10, 13 check 7) on simulated data with known values: S1, clustered shares (S2, S4),
S7 SDR replicate variance, nu, H1 heterogeneity, and the rater's modal label, agreement
statistics, validation half, author subsample and determinism."""
import numpy as np
import pandas as pd
import pyfixest as pf
import pytest

from ailabor.analysis import p2_secondary as sec
from ailabor.analysis import p2_sim as sim


def test_s1_recovers_coefficient():
    rng = np.random.default_rng(0)
    rows = []
    E = rng.normal(size=80)
    a = rng.normal(0, 0.05, 80)
    for o in range(80):
        for post in (0, 1):
            for _ in range(rng.integers(1, 4)):
                y = int(rng.integers(2016, 2022)) if post == 0 else int(rng.integers(2023, 2027))
                rows.append({"occ": o, "year": y, "post": post, "E": E[o],
                             "share_new": 0.2 + a[o] + 0.04 * E[o] * post
                             + rng.normal(0, 0.02)})
    d = pd.DataFrame(rows)
    r = sec.s1_panel(d)
    assert r["est"] == pytest.approx(0.04, abs=3 * r["se"])
    cs = sec.s1_cross_section(d)
    assert set(cs) == {"pre", "post"}


def test_clustered_share_equals_feols():
    rng = np.random.default_rng(1)
    occ = rng.integers(0, 40, 600)
    f = (rng.uniform(size=600) < 0.2 + 0.1 * (occ % 3)).astype(float)
    r = sec.clustered_share(f, occ)
    m = pf.feols("f ~ 1", data=pd.DataFrame({"f": f, "occ": occ}), vcov={"CRV1": "occ"})
    assert r["share"] == pytest.approx(f.mean())
    assert r["se"] == pytest.approx(float(m.tidy()["Std. Error"].iloc[0]), rel=1e-3)


def test_shares_by_and_difference():
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"occ": rng.integers(0, 50, 1000), "new": rng.integers(0, 2, 1000)})
    d["reason_cost"] = (rng.uniform(size=1000) < 0.3 + 0.2 * d.new).astype(float)
    s = sec.shares_by(d, "reason_cost", ["new"])
    assert len(s) == 2
    diff = sec.share_difference(d, "reason_cost", "new")
    assert diff["est"] == pytest.approx(s.share.iloc[1] - s.share.iloc[0])


def test_sdr_share():
    rng = np.random.default_rng(3)
    n = 500
    f = rng.integers(0, 2, n)
    w0 = rng.uniform(50, 150, n)
    wr = w0[:, None] * rng.choice([0.29, 1.0, 1.71], size=(n, 80))
    r = sec.sdr_share(f, w0, wr)
    th = np.sum(w0 * f) / w0.sum()
    thr = (wr * f[:, None]).sum(0) / wr.sum(0)
    assert r["share"] == pytest.approx(th)
    assert r["se"] == pytest.approx(np.sqrt(4 / 80 * np.sum((thr - th) ** 2)))
    c = sec.sdr_change(f, w0, wr, f, w0, wr)
    assert c["change"] == 0 and c["se"] == pytest.approx(np.sqrt(2) * r["se"])


def test_nu_rate():
    k = np.array([10, 20, 30])
    n = np.array([1000, 1000, 1000])
    r = sec.nu_rate(k, n, years=4.0)
    assert r["nu"] == pytest.approx(60 / 3000 * 1000 / 4)


def test_h1_by_group_runs_with_bh():
    lay = sim.h1_layout(2, "large")
    rng = np.random.default_rng(4)
    out = sim.h1_outcome(lay, 0.2, 0.0, 1.0, rng)
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    w["wage_t"] = rng.integers(1, 4, len(w))
    r = sec.h1_by_group(w, "wage_t")
    assert len(r) == 3 and (r.q >= r.p - 1e-12).all()


# --------------------------------------------------------------------------- rater

def test_modal_label():
    assert sec.modal_label(["E1", "E1", "E0"]) == "E1"
    assert sec.modal_label(["E3", "E2", "E0"]) == "E2"     # E3 folds into E2
    assert sec.modal_label(["E0", "E1", "E2"]) == "E0"     # no mode: first prompt
    # author decision 2026-11-09: mode over the usable wordings only
    assert sec.modal_label([None, "E1", "E1"]) == "E1"
    assert sec.modal_label(["E2", float("nan"), "E0"]) == "E2"   # two differ: first usable
    assert sec.modal_label([None, "E0", "E1"]) == "E0"
    assert sec.modal_label([None, None, "E3"]) == "E2"
    assert sec.modal_label([None, None, None]) is None and sec.modal_label([]) is None
    assert sec.modal_label(["E1", "E0", "E0", "E1"]) == "E1"     # tie of modes: first one


def test_modal_rule_on_simulated_missingness():
    """Simulated items: a true label, three noisy wordings, and wordings lost at random at known
    rates. The rule must equal a brute-force statement of the 2026-11-09 decision on every item,
    lose an item only when all three wordings are lost (share p0 p1 p2), and recover the true
    label at least as often as the old rule on the items the old rule kept."""
    rng = np.random.default_rng(20261109)
    n, labs = 20000, np.array(["E0", "E1", "E2", "E3"])
    truth = rng.choice(labs[:3], n, p=[0.55, 0.15, 0.30])
    W = np.where(rng.random((n, 3)) < 0.75, truth[:, None], rng.choice(labs, (n, 3))).astype(object)
    loss = np.array([0.30, 0.40, 0.50])
    W[rng.random((n, 3)) < loss] = None

    def brute(row):
        u = ["E2" if x == "E3" else x for x in row if x is not None]
        if not u:
            return None
        c = {x: u.count(x) for x in u}
        m = [x for x in c if c[x] == max(c.values())]
        return m[0] if max(c.values()) > 1 and len(m) == 1 else u[0]

    got = np.array([sec.modal_label(list(r)) for r in W], dtype=object)
    assert all(g == brute(r) for g, r in zip(got, W))
    none = np.array([g is None for g in got])
    assert (none == np.all(W == None, axis=1)).all()
    assert none.mean() == pytest.approx(np.prod(loss), abs=4 * np.sqrt(np.prod(loss) / n))
    old_kept = np.all(W != None, axis=1)
    assert (~none).sum() > old_kept.sum()                               # more items kept
    t = np.where(truth == "E3", "E2", truth)
    old = np.array([sec.modal_label(list(r)) for r in W[old_kept]], dtype=object)
    assert np.mean(old == t[old_kept]) == pytest.approx(np.mean(got[old_kept] == t[old_kept]))
    # on items with one or two usable wordings the label is still informative
    part = ~none & ~old_kept
    assert np.mean(got[part] == t[part]) > 0.7


def test_validation_stats_known_values():
    h = pd.Series(["E0", "E1", "E2", "E0", "E1", "E0"] * 20)
    occ = pd.Series(np.repeat(np.arange(12), 10))
    perfect = sec.validation_stats(h, h, occ)
    assert perfect["kappa3"] == pytest.approx(1.0) and perfect["agree3"] == 1.0
    assert perfect["spearman_occ"] == pytest.approx(1.0)
    flipped = h.map({"E0": "E1", "E1": "E0", "E2": "E2"})
    r = sec.validation_stats(flipped, h, occ)
    assert r["agree3"] == pytest.approx(20 / 120)
    # hand kappa: po = 1/6; both marginals (E0 .5 / .333, E1 .333 / .5, E2 1/6) -> pe
    pe = 0.5 * (1 / 3) + (1 / 3) * 0.5 + (1 / 6) ** 2
    assert r["kappa3"] == pytest.approx((1 / 6 - pe) / (1 - pe))


def test_validation_half_and_subsample():
    occ = [f"{i:02d}-{j:04d}.00" for i in range(11, 54) for j in range(20)]
    a1, b1 = sec.validation_half(occ, 7)
    a2, _b2 = sec.validation_half(occ, 7)
    assert a1 == a2 and not set(a1) & set(b1) and len(a1) + len(b1) == len(occ)
    s = sec.author_subsample(list(range(300)), list(range(1000, 2000)), 8)
    assert len(s) == 150 and sum(x < 1000 for x in s) == 75
    assert s == sec.author_subsample(list(range(300)), list(range(1000, 2000)), 8)


def test_rater_determinism_with_fake_rater():
    def fake(prompt, occ_title, text, seed):
        h = (hash((prompt, occ_title, text, seed)) & 0xFFFF) % 3   # deterministic per process
        return ["E0", "E1", "E2"][h]
    items = pd.DataFrame({"item_id": range(40), "occ_title": ["Clerk"] * 40,
                          "text": [f"task {i}" for i in range(40)]})
    r1 = sec.rate(items, fake, ["p1", "p2", "p3"], 3)
    r2 = sec.rate(items, fake, ["p1", "p2", "p3"], 3)
    assert sec.ratings_digest(r1) == sec.ratings_digest(r2)
    assert set(r1.score) <= {0.0, 0.5, 1.0}
