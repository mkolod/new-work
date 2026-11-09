"""Paper 2, the level calibration of section 4.4 (p2_calibration; author decisions 2026-11-09) on
simulated validation and H2 data with a known map (section 13 item 7): known per-group
intercepts and slopes recovered; the small-group, no-occupation and slope <= 0 fallbacks to the
pooled map; unclipped application; a shift-only map leaves theta unchanged (the occupation effects
absorb a_g); bootstrap interval coverage on a small fixed-seed simulation; calibrated_all end to
end on simulated inputs; the real loader refuses before the tag."""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_calibration as CAL
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P

TRUE = {"11": (0.05, 0.80), "15": (-0.03, 1.20), "29": (0.10, 0.60), "43": (0.00, 1.00)}


def _val(rng, n_per=(30, 40, 25, 20), noise=0.03, true=TRUE, extra=None):
    """Validation occupation means: rbar uniform, hbar = a_g + b_g rbar + e."""
    rows = []
    for (g, (a, b)), n in zip(true.items(), n_per):
        r = rng.uniform(0.05, 0.65, n)
        h = a + b * r + rng.normal(0, noise, n)
        rows += [{"occ": f"{g}-{k:04d}.00", "group": g, "h": hh, "r": rr, "tasks": 20}
                 for k, (hh, rr) in enumerate(zip(h, r))]
    for g, (a, b, n) in (extra or {}).items():
        r = rng.uniform(0.05, 0.65, n)
        rows += [{"occ": f"{g}-{k:04d}.00", "group": g, "h": a + b * rr, "r": rr, "tasks": 20}
                 for k, rr in enumerate(r)]
    return pd.DataFrame(rows)


def test_known_map_recovered_exactly_and_with_noise():
    rng = np.random.default_rng(1)
    m = CAL.fit_map(_val(rng, noise=0.0))
    for g, (a, b) in TRUE.items():
        assert m["groups"][g]["own"]
        assert m["groups"][g]["a"] == pytest.approx(a, abs=1e-12)
        assert m["groups"][g]["b"] == pytest.approx(b, abs=1e-12)
    m = CAL.fit_map(_val(rng, n_per=(400, 400, 400, 400), noise=0.02))
    for g, (a, b) in TRUE.items():
        assert m["groups"][g]["a"] == pytest.approx(a, abs=0.01)
        assert m["groups"][g]["b"] == pytest.approx(b, abs=0.02)


def test_pooled_map_is_ols_on_all_occupations():
    om = _val(np.random.default_rng(2))
    m = CAL.fit_map(om)
    b, a = np.polyfit(om.r, om.h, 1)
    assert m["pooled"]["a"] == pytest.approx(a) and m["pooled"]["b"] == pytest.approx(b)
    assert m["pooled"]["n"] == len(om)


def test_fallbacks_small_group_slope_nonpositive_and_absent_group():
    rng = np.random.default_rng(3)
    om = _val(rng, extra={"23": (0.3, 0.5, 9), "21": (0.2, 0.7, 10), "35": (0.6, -0.4, 14)})
    m = CAL.fit_map(om, min_occ=10)
    p = m["pooled"]
    assert not m["groups"]["23"]["own"] and m["groups"]["23"]["reason"] == "fewer than 10"
    assert (m["groups"]["23"]["a"], m["groups"]["23"]["b"]) == (p["a"], p["b"])
    assert m["groups"]["21"]["own"]                           # exactly 10: its own map
    assert m["groups"]["21"]["b"] == pytest.approx(0.7)
    assert not m["groups"]["35"]["own"] and m["groups"]["35"]["reason"] == "slope <= 0"
    assert m["groups"]["35"]["b_own"] == pytest.approx(-0.4)
    assert (m["groups"]["35"]["a"], m["groups"]["35"]["b"]) == (p["a"], p["b"])
    a, b = CAL.coefficients(m, ["55", "23", "15"])            # 55: no validation occupation
    assert (a[0], b[0]) == (p["a"], p["b"]) and (a[1], b[1]) == (p["a"], p["b"])
    assert (a[2], b[2]) == (m["groups"]["15"]["a"], m["groups"]["15"]["b"])
    rep = CAL.report_map(m)
    assert rep["pooled_groups"] == ["23", "35"]
    assert rep["occupations_in_pooled_groups"] == 23
    # a constant rater mean inside a large group: slope not estimable -> pooled
    om2 = pd.concat([om, pd.DataFrame({"occ": [f"47-{k:04d}.00" for k in range(12)],
                                       "group": "47", "h": rng.uniform(0, 1, 12), "r": 0.3,
                                       "tasks": 5})])
    assert CAL.fit_map(om2)["groups"]["47"]["reason"] == "slope not estimable"


def test_application_is_unclipped():
    m = {"pooled": {"a": 0.0, "b": 1.0, "n": 1},
         "groups": {"15": {"a": -0.2, "b": 1.5, "n": 20, "own": True, "reason": ""},
                    "29": {"a": 0.4, "b": 1.3, "n": 20, "own": True, "reason": ""}}}
    x = np.array([0.0, 0.5, 1.0, 0.0, 1.0, np.nan])
    g = ["15", "15", "15", "29", "29", "29"]
    y = CAL.apply(x, g, m)
    assert y[:5] == pytest.approx([-0.2, 0.55, 1.3, 0.4, 1.7])
    assert np.nanmin(y) < 0 and np.nanmax(y) > 1 and np.isnan(y[5])


def test_occ_means_use_modal_labels_on_the_same_tasks():
    occ = ["15-1252.00"] * 3 + ["29-1141.00"] * 2
    human = ["E1", "E0", "E3", "E2", "E1"]
    rater = ["E1", "E1", None, "E0", "E1"]                  # a missing label drops the task
    om = CAL.occ_means(occ, human, rater)
    o15 = om.set_index("occ").loc["15-1252.00"]
    assert (o15.h, o15.r, o15.tasks, o15.group) == (0.5, 1.0, 2, "15")
    o29 = om.set_index("occ").loc["29-1141.00"]
    assert (o29.h, o29.r) == (0.75, 0.5)


def test_pums_major_group():
    mem = pd.DataFrame({"pums": ["1005", "7640", "7640", "7640"],
                        "soc": ["15-1221", "49-9081", "40-9095", "49-9099"]})
    assert CAL.pums_major(mem).to_dict() == {"1005": "15", "7640": "49"}


def test_bootstrap_resamples_within_groups_reproducibly():
    om = _val(np.random.default_rng(4), extra={"23": (0.3, 0.5, 4)})
    b1 = CAL.bootstrap_maps(om, 30, 20261110)
    b2 = CAL.bootstrap_maps(om, 30, 20261110)
    assert [x["pooled"]["b"] for x in b1] == [x["pooled"]["b"] for x in b2]
    for x in b1:
        assert {g: v["n"] for g, v in x["groups"].items()} == om.group.value_counts().to_dict()
        assert not x["groups"]["23"]["own"]
    assert np.std([x["groups"]["15"]["b"] for x in b1]) > 0


def _h2(rng, theta, true=TRUE, n_occ=(10, 10, 10, 10), sd_occ=0.15, sd_u=0.2):
    """H2-type items on the human scale, then mapped to the rater's scale by the inverse of the
    true group map, so the calibrated score is the human-scale score exactly."""
    rows = []
    tid = 0
    for (g, (a, b)), n in zip(true.items(), n_occ):
        for k in range(n):
            o = f"{g}-{9000 + k:04d}.00"
            gam = 0.4 + rng.normal(0, sd_occ)
            for _ in range(6):
                tid += 1
                for new in (1, 0, 0):
                    y = gam + theta * new + rng.normal(0, sd_u)
                    rows.append({"occ": o, "g": g, "is_new": new, "task_id": tid if new else -tid,
                                 "pair_id": tid, "ai_flag": False, "x": (y - a) / b})
    d = pd.DataFrame(rows)
    d["item"] = [f"i{i:06d}" for i in range(len(d))]
    return d


def _theta(d, m):
    y = CAL.apply(d.x, d.g, m)
    return est.within_gap(y, d.is_new.to_numpy(float), d.occ.to_numpy())


def test_shift_only_map_leaves_theta_unchanged():
    d = _h2(np.random.default_rng(5), -0.1)
    raw = est.within_gap(d.x.to_numpy(float), d.is_new.to_numpy(float), d.occ.to_numpy())
    m = {"pooled": {"a": 0.0, "b": 1.0, "n": 1},
         "groups": {g: {"a": 0.1 * k, "b": 1.0, "n": 20, "own": True, "reason": ""}
                    for k, g in enumerate(TRUE)}}
    assert _theta(d, m)["est"] == pytest.approx(raw["est"], abs=1e-12)
    assert _theta(d, m)["se"] == pytest.approx(raw["se"], rel=1e-9)


def test_calibrated_theta_recovers_human_scale_theta():
    rng = np.random.default_rng(6)
    d = _h2(rng, -0.1, n_occ=(80, 80, 80, 80))
    m = CAL.fit_map(_val(rng, noise=0.0))
    raw = est.within_gap(d.x.to_numpy(float), d.is_new.to_numpy(float), d.occ.to_numpy())
    cal = _theta(d, m)
    assert abs(cal["est"] + 0.1) < 2.5 * cal["se"]
    # the raw gap is on the rater's scale: theta / b_g, averaged over the (equal-sized) groups
    assert abs(raw["est"] + 0.1 * np.mean([1 / b for _, b in TRUE.values()])) < 2.5 * raw["se"]


def test_bootstrap_interval_coverage_fixed_seed():
    """200 replications, 200 bootstrap maps each (seed fixed): the 95% interval of the calibrated
    theta (variance given the map + bootstrap variance of the map, t(G - 1) critical value) covers
    the human-scale theta in 0.91-0.99 of replications; the given-map interval alone undercovers
    when the map is noisy (small validation set)."""
    rng = np.random.default_rng(20261110)
    theta, R, B = -0.1, 200, 200
    hit, hit_given = 0, 0
    for _ in range(R):
        om = _val(rng, n_per=(12, 14, 12, 12), noise=0.08)
        d = _h2(rng, theta, n_occ=(15, 15, 15, 15), sd_u=0.15)
        m = CAL.fit_map(om)
        boot = CAL.bootstrap_maps(om, B, int(rng.integers(2**31)))
        res = CAL.calibrated_block(lambda mm: {"t": _theta(d, mm)}, m, boot)["t"]
        lo, hi = res["ci95"]
        hit += lo <= theta <= hi
        g = _theta(d, m)
        hit_given += g["ci95"][0] <= theta <= g["ci95"][1]
    print(f"coverage total {hit / R:.3f}, given the map only {hit_given / R:.3f}")
    assert 0.91 <= hit / R <= 0.99, hit / R
    assert hit_given < hit


def test_combine_uses_raw_critical_values():
    given = {"est": 0.2, "se": 0.1, "G": 11, "N": 99, "p": 0.07, "ci90": (0.2 - 0.18, 0.2 + 0.18),
             "ci95": (0.2 - 0.22, 0.2 + 0.22), "margin": {}, "label": "x"}
    r = CAL.combine(given, [0.1, 0.3, 0.1, 0.3, 0.1, 0.3], delta=0.1)
    se = np.sqrt(0.01 + np.var([0.1, 0.3] * 3, ddof=1))
    assert r["se"] == pytest.approx(se)
    assert r["ci95"][1] - r["est"] == pytest.approx(2.2 * se)
    assert r["ci90"][1] - r["est"] == pytest.approx(1.8 * se)
    assert r["margin"] == est.margin_position(r["ci90"], 0.1)
    assert r["N"] == 99 and r["label"] == "x [calibrated]"
    share = CAL.combine({"share": 0.3, "se": 0.05, "ci95": (0.2, 0.4), "n": 5, "G": 3},
                        [0.3, 0.3])
    assert "p" not in share and "ci90" not in share and share["se"] == pytest.approx(0.05)


def _inputs(rng):
    d = _h2(rng, -0.1, n_occ=(12, 12, 12, 12))
    d["task_type"] = rng.choice(["Core", "Supplemental"], len(d), p=[0.7, 0.3])
    d.loc[rng.random(len(d)) < 0.05, "ai_flag"] = True
    score = np.clip(d.x, 0, 1).round(1)
    items = d.drop(columns=["x", "g"])
    prim = pd.DataFrame({"item": d["item"], "score": score})
    check = prim.assign(score=np.clip(score + rng.normal(0, 0.1, len(d)), 0, 1))
    human = pd.Series(rng.choice(["E0", "E1", "E2"], len(d)),
                      index=d.task_id.to_numpy()).groupby(level=0).first()
    s3 = pd.DataFrame({"occ": rng.choice(["1005", "7640", "9999"], 300),
                       "is_new": np.tile([1, 0, 0], 100)})
    s3["item"] = [f"t{i:06d}" for i in range(300)]
    s3p = pd.DataFrame({"item": s3["item"], "score": rng.choice([0, 0.5, 1], 300)})
    nk = items[items.is_new == 1].assign(item=lambda x: "n" + x["item"].str[1:],
                                         domain_source=lambda x: rng.choice(
                                             ["Analyst", "Occupational Expert"], len(x)))
    nkp = prim[prim["item"].isin(items.loc[items.is_new == 1, "item"])].assign(
        item=lambda x: "n" + x["item"].str[1:])
    return {"h2_items": items, "h2_primary": prim, "h2_check": check, "human": human,
            "s3_items": s3, "s3_primary": s3p, "noninc_items": nk, "noninc_primary": nkp,
            "s3_groups": pd.Series({"1005": "15", "7640": "49"}),
            "val_primary": _val(rng, extra={"23": (0.3, 0.5, 3)}),
            "val_check": _val(rng, true={g: (a + 0.05, b * 0.9) for g, (a, b) in TRUE.items()})}


def test_calibrated_all_end_to_end_on_simulated_inputs():
    c = A.cfg()
    c = {**c, "rater": {**c["rater"], "calibration": {**c["rater"]["calibration"],
                                                      "bootstrap_draws": 50}}}
    rng = np.random.default_rng(7)
    i = _inputs(rng)
    out = A.calibrated_all({}, c, i)
    assert set(out["primary"]) == {"h2_primary", "h2_all_statements", "flagged_new", "r7_core",
                                   "r8_human_comparators", "s3"}
    assert set(out["check"]) == {"r8_second_model"}
    assert set(out["noninc_statements"]) == {"Analyst", "Occupational Expert"}
    assert out["maps"]["primary"]["pooled_groups"] == ["23"]
    assert out["maps"]["primary"]["model"] == c["rater"]["primary"]
    assert out["maps"]["check"]["model"] == c["rater"]["check"]
    for r in (*out["primary"].values(), *out["check"].values(), *out["noninc_statements"].values()):
        assert np.isfinite(r["se"]) and r["se"] >= r["se_given_map"] and r["bootstrap_draws"] == 50
    h = out["primary"]["h2_primary"]
    assert {"est", "ci90", "ci95", "p", "margin", "N", "G"} <= set(h)
    # the point estimate is the raw computation on x~ under the point map
    m = CAL.fit_map(i["val_primary"])
    g = pd.Series(CAL.soc_major(i["h2_items"].occ).to_numpy(), index=i["h2_items"]["item"])
    raw_on_cal = A.analyse_h2(i["h2_items"], CAL.apply_ratings(i["h2_primary"], g, m), c)
    assert h["est"] == pytest.approx(raw_on_cal["primary"]["est"], abs=1e-12)
    assert h["se_given_map"] == pytest.approx(raw_on_cal["primary"]["se"], abs=1e-12)
    assert out["section11"]["shelter_percentile"] == pytest.approx(est.h2_shelter(h["est"]))


def test_real_maps_refused_before_tag():
    if P.has_tag():
        pytest.skip("tag exists")
    with pytest.raises(PermissionError):
        CAL.validation_occ_means(A.cfg()["rater"]["primary"])
