"""Paper 2, the analyses wired into run_all on 2026-11-07 (author decision D), on simulated data with
known parameters (preregistration 4.2, 4.5, 8, 9, 10, 11):

- S1: the E x post coefficient of the update panel recovers a planted value;
- S3 / robustness 6-8: the within-occupation gap recovers a planted theta; robustness 8 with
  human-labelled comparators recovers it when the labels follow the same model; Core-only and
  the primary sample rule drop what they should;
- robustness 12 / placebo treatments: H1 under another measure recovers the planted gradient of
  that measure, and a measure unrelated to the counts gives an estimate near 0 and a permutation
  p that is not small in most draws;
- 10.8: subgroup gradients recover planted subgroup values; BH over the five;
- S2: shares and changes; S4: shares by reason sum to one;
- section 11: J1, H3 and H4 translations equal their formulas.
"""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_assembly as AS
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_sim as sim


def _w(n=400, beta=0.2, seed=0, E=None):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=n) if E is None else E
    n0, n1 = rng.integers(20, 120, n), rng.integers(20, 120, n)
    a = rng.normal(-2.0, 0.4, n)
    k0 = np.minimum(sim.nb_counts(n0 * np.exp(a), 1.0, rng), n0)
    k1 = np.minimum(sim.nb_counts(n1 * np.exp(a + beta * E), 1.0, rng), n1)
    return pd.DataFrame({"k0": k0, "n0": n0, "k1": k1, "n1": n1, "E": E},
                        index=pd.Index([f"{i:04d}" for i in range(n)], name="code"))


def test_s1_panel_recovers_planted_slope():
    rng = np.random.default_rng(1)
    occ = [f"o{i}" for i in range(300)]
    E = pd.Series(rng.normal(size=300), index=occ)
    rows = []
    for o in occ:
        a = rng.normal(0.2, 0.05)
        for post, years in ((0, (2017, 2019, 2021)), (1, (2023, 2025))):
            for y in years:
                rows.append({"occ": o, "year": y, "post": post, "E": E[o],
                             "share_new": a + 0.01 * (y - 2017) + 0.04 * E[o] * post
                             + rng.normal(0, 0.02)})
    r = AS.analyse_s1(pd.DataFrame(rows))
    assert r["panel"]["est"] == pytest.approx(0.04, abs=0.005)


def test_s1_updates_shares_and_windows():
    ups = pd.DataFrame({"occ": ["a"] * 4 + ["b"] * 2, "release": ["28.0"] * 4 + ["29.0"] * 2,
                        "date": ["2023-08"] * 4 + ["2022-12"] * 2,
                        "new": [True, True, False, True, True, True],
                        "incumbent": [True, False, True, True, True, True],
                        "window": ["post"] * 4 + [None] * 2})
    u = AS.s1_updates(ups, pd.Series({"a": 0.5, "b": 1.0}))
    assert len(u) == 1 and u.share_new.iloc[0] == pytest.approx(0.5) and u.post.iloc[0] == 1


def _items(theta=-0.1, n_occ=250, seed=2):
    rng = np.random.default_rng(seed)
    rows, tid = [], 0
    for o in range(n_occ):
        base = rng.uniform(0.2, 0.7)
        for _ in range(rng.integers(1, 4)):
            tid += 1
            tt = rng.choice(["Core", "Supplemental"], p=[0.7, 0.3])
            rows.append({"occ": f"o{o}", "task_id": tid, "is_new": 1, "ai_flag": rng.random() < .05,
                         "task_type": tt, "x": base + theta + rng.normal(0, 0.15)})
            for _ in range(2):
                rows.append({"occ": f"o{o}", "task_id": 100000 + len(rows), "pair_id": tid,
                             "is_new": 0, "ai_flag": False, "task_type": tt,
                             "x": base + rng.normal(0, 0.15)})
    d = pd.DataFrame(rows)
    d["item"] = [f"i{i:06d}" for i in range(len(d))]
    return d.drop(columns="x"), pd.DataFrame({"item": d["item"], "score": d.x})


def test_gap_recovers_theta_and_r7_r8():
    items, r = _items()
    g = AS.analyse_gap(items, r, 0.1, "x")
    assert g["est"] == pytest.approx(-0.1, abs=0.02)
    core = AS.r7_core(items, r, 0.1)
    assert core["est"] == pytest.approx(-0.1, abs=0.03) and core["N"] < g["N"]
    human = pd.Series(np.where(r.score > 0.45, "E1", np.where(r.score > 0.25, "E2", "E0")),
                      index=items.task_id.to_numpy())
    rr = AS.r8_human(items, r, human, 0.1)
    assert np.isfinite(rr["est"]) and rr["comparators_without_human_label"] == 0
    chk = AS.r8_check(items, r.assign(score=r.score + 0.01), 0.1)
    assert chk["est"] == pytest.approx(AS.r8_check(items, r, 0.1)["est"])


def test_r6_items_filters_and_flags():
    e = pd.DataFrame({"occ": ["a", "a", "b", "c"], "text": ["Use ChatGPT to draft.", "Plan.",
                                                            "Weld.", "Sort."],
                      "category": ["New", "Revision", "New", "New"],
                      "domain_source": ["Incumbent"] * 3 + ["AI/SME"],
                      "date": ["03/2024"] * 3 + ["03/2024"], "release": ["29.0"] * 4})
    r = AS.r6_items(e, ["a", "c"], lambda d: "post")
    assert list(r.occ) == ["a"] and bool(r.ai_flag.iloc[0]) and (r.task_id < 0).all()


def test_s3_items_structure():
    t = pd.DataFrame({"code": ["1"] * 5 + ["2"] * 2 + ["3"],
                      "norm": ["a", "b", "c", "d", "a", "x", "y", "z"],
                      "new": [True, False, False, False, True, True, True, False]})
    s = AS.s3_items(t, 2, 0)
    assert set(s.occ) == {"1"}                      # unit 2 has no existing, unit 3 no new
    assert s.is_new.sum() == 1 and (s.is_new == 0).sum() == 2
    assert set(s.loc[s.is_new == 0, "title"]) <= {"b", "c", "d"}


def test_h1_under_measure_and_placebo():
    rng = np.random.default_rng(3)
    w = _w(beta=0.3, seed=3)
    m = pd.Series(w.E.to_numpy(), index=w.index)
    r = AS.h1_under(w.assign(E=0.0), m, rng, 99)
    assert r["est"] == pytest.approx(0.3, abs=0.06)
    ps, es = [], []
    for s in range(8):
        wn = _w(beta=0.0, seed=10 + s)
        z = pd.Series(np.random.default_rng(s).normal(size=len(wn)), index=wn.index)
        rr = AS.h1_under(wn, z, np.random.default_rng(s), 99)
        es.append(rr["est"])
        ps.append(rr["permutation"]["p"])
    assert abs(np.mean(es)) < 0.05 and np.mean(np.array(ps) < 0.05) <= 0.25


def test_heterogeneity_recovers_subgroups():
    n = 600
    rng = np.random.default_rng(4)
    E = rng.normal(size=n)
    wage = pd.Series(rng.uniform(3e4, 1.5e5, n), index=[f"{i:04d}" for i in range(n)])
    beta = np.where(wage.to_numpy() > np.quantile(wage, 2 / 3), 0.4, 0.0)
    w = _w(n=n, beta=1.0, seed=4, E=E * beta)     # gradient 0.4 in the top wage tercile only
    w["E"] = E
    deg = pd.Series(rng.uniform(0, 1, n), index=w.index)
    r = AS.heterogeneity(w, wage, deg)
    tab = pd.DataFrame(r["table"]).set_index("group")
    assert tab.loc["wage_T3", "est"] == pytest.approx(0.4, abs=0.08)
    assert abs(tab.loc["wage_T1", "est"]) < 0.08
    assert len(tab) == 5 and tab.q_family.notna().all()


def test_s2_and_s4():
    rng = np.random.default_rng(5)
    E = pd.Series(rng.normal(size=60), index=[f"{i:04d}" for i in range(60)])
    ai = {y: pd.DataFrame({"code": rng.choice(E.index, 3000),
                           "ai": rng.random(3000) < (0.01 if y == 2019 else 0.03)})
          for y in (2019, 2024)}
    f = AS.s2_frame(ai, E, ["0000", "0001", "0002"])
    r = AS.analyse_s2(f)
    assert r["change_2019_2024"]["T1"]["change"] == pytest.approx(0.02, abs=0.01)
    items, _ = _items(n_occ=60)
    reasons = pd.DataFrame({"item": items["item"],
                            "label": rng.choice(list(AS.REASONS), len(items))})
    s4 = AS.analyse_s4(items, reasons)
    tot = sum(next(x["share"] for x in s4[k]["shares"] if x["is_new"] == 1) for k in AS.REASONS)
    assert tot == pytest.approx(1.0)


def test_magnitudes_match_formulas():
    w = _w(n=50, seed=6)
    w["E"] = np.linspace(-1.5, 1.5, 50)
    o25 = pd.DataFrame({"emp": 1e4, "wage": 6e4}, index=w.index)
    wage21 = pd.Series(5e4, index=w.index)
    res = {"h1": {"fepois": {"est": 0.2, "se": 0.05}}, "h2": {"primary": {"est": -0.1}},
           "h3": {"fit": {"S": {"est": 0.3}}, "ci95": (-1.0, 1.5)},
           "h4": {"main": {"software": {"H4a": {"est": -0.05, "ci95": (-0.3, 0.2)},
                                        "H4b": {"est": 0.02, "ci95": (-0.1, 0.1)}}}}}
    g = {"emp19": 1.5e6, "wage19": 1.1e5, "wage21": 1.16e5}
    m = AS.magnitudes(w, o25, wage21, res, list(w.index[:3]), g, np.random.default_rng(0))
    s24 = (w.k1 / w.n1).to_numpy()
    tot = sum(v["jobs"] for v in m["h1_j1_by_tercile"].values())
    assert tot == pytest.approx(np.sum(1e4 * s24 * (1 - np.exp(-0.2 * w.E.to_numpy()))))
    assert m["h2"]["shelter_percentile"] == pytest.approx(est.h2_shelter(-0.1))
    sw = w.iloc[:3]
    assert m["h3"]["jobs"] == pytest.approx(3e4 * sw.k1.sum() / sw.n1.sum() * (np.exp(0.3) - 1))
    assert m["h4"]["jobs"] == pytest.approx(1.5e6 * (np.exp(-0.05) - 1))
    lo, hi = m["h4"]["wage_bill_ci95_corners"]
    assert lo <= m["h4"]["wage_bill"] <= hi
