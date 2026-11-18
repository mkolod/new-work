"""Paper 2, `p2_analysis.secondary_all` end to end on simulated inputs (no file is read): every item
wired on 2026-11-07 runs and returns its block; the guard still refuses the real run before the
tag; the items stage writes keys and blind files that hold only item, occupation title and text.
"""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_assembly as AS
from ailabor.analysis import p2_figures as F
from ailabor.analysis import p2_load as P

KEYS = {"s1", "s2", "s3", "s4", "bh_s1_s3", "heterogeneity", "r5_unweighted",
        "r6_emerging_tasks", "r7_core", "r8_second_model", "r8_human_comparators",
        "r9_h3_no_exposure", "r12_measures", "bh_measures", "placebo_treatments",
        "noninc_statements", "magnitudes"}


def _inputs(res, extra, seed=0):
    rng = np.random.default_rng(seed)
    w = extra["w"]
    items = extra["h2_items"].copy()
    items["task_type"] = rng.choice(["Core", "Supplemental"], len(items), p=[0.7, 0.3])
    prim = items[["item", "score"]]
    items = items.drop(columns="score")
    occ = items.occ.unique()
    Eon = pd.Series(rng.normal(size=len(occ)), index=occ)
    ups = []
    for o in occ:
        for y, win in ((2018, "pre"), (2020, "pre"), (2024, "post")):
            k = int(rng.integers(5, 15))
            ups.append(pd.DataFrame({"occ": o, "release": str(y), "date": f"{y}-06",
                                     "new": rng.random(k) < 0.2, "incumbent": True,
                                     "window": win}))
    ups = pd.concat(ups, ignore_index=True)
    s3 = items[["occ", "is_new", "item"]].assign(item=lambda d: "t" + d["item"].str[1:])
    s3p = prim.assign(item=lambda d: "t" + d["item"].str[1:])
    r6 = items.assign(item=lambda d: "r" + d["item"].str[1:])
    r6p = prim.assign(item=lambda d: "r" + d["item"].str[1:])
    nk = items[items.is_new == 1].assign(item=lambda d: "n" + d["item"].str[1:],
                                         domain_source=lambda d: rng.choice(
                                             ["Analyst", "Occupational Expert"], len(d)))
    nkp = prim.assign(item=lambda d: "n" + d["item"].str[1:])
    Es = {m: pd.Series(w.E.to_numpy() + rng.normal(0, 0.5, len(w)), index=w.index)
          for m in set(P.MEASURES_12 + P.PLACEBO_TREATMENTS)}
    units = w.index
    return {"h2_items": items, "h2_primary": prim, "updates": ups, "onet_E": Eon,
            "s3_items": s3, "s3_primary": s3p,
            "h2_why": pd.DataFrame({"item": items["item"],
                                    "label": rng.choice(list(AS.REASONS), len(items))}),
            "h2_check": prim.assign(score=np.clip(prim.score + rng.normal(0, .1, len(prim)), 0, 1)),
            "human": pd.Series(rng.choice(["E0", "E1", "E2"], len(items)),
                               index=items.task_id.to_numpy()).groupby(level=0).first(),
            "oews21": pd.DataFrame({"emp": rng.uniform(1e4, 5e5, len(units)),
                                    "wage": rng.uniform(3e4, 1.5e5, len(units))}, index=units),
            "oews25": pd.DataFrame({"emp": rng.uniform(1e4, 5e5, len(units)),
                                    "wage": rng.uniform(3e4, 1.5e5, len(units))}, index=units),
            "degree": pd.Series(rng.uniform(0, 1, len(units)), index=units),
            "r6_items": r6, "r6_primary": r6p, "noninc_items": nk, "noninc_primary": nkp,
            "measures": Es, "h4_group": {"emp19": 1.5e6, "wage19": 1.1e5, "wage21": 1.16e5}}


@pytest.fixture(scope="module")
def run():
    res, extra = F.simulated_results(perms=49, sets=100)
    c = A.cfg()
    c = {**c, "inference": {**c["inference"], "h1_permutations": 49, "h3_random_sets": 100},
         "groups": {**c["groups"], "software_census": ["0000", "0001", "0002"]}}
    w = extra["w"]
    rng = np.random.default_rng(1)
    t = {("ai_title", y): pd.DataFrame({"code": rng.choice(w.index, 2000),
                                        "ai": rng.random(2000) < 0.02}) for y in (2019, 2024)}
    return A.secondary_all(w, t, res, np.random.default_rng(2), c, _inputs(res, extra))


def test_every_block_present(run):
    assert set(run) == KEYS
    assert set(run["r12_measures"]) == set(P.MEASURES_12)
    assert set(run["placebo_treatments"]) == set(P.PLACEBO_TREATMENTS)
    assert {"wage_T1", "wage_T2", "wage_T3", "majority_degree", "not_majority_degree"} == {
        r["group"] for r in run["heterogeneity"]["table"]}


def test_blocks_finite(run):
    for k in ("s3", "r6_emerging_tasks", "r7_core", "r8_second_model", "r8_human_comparators"):
        assert np.isfinite(run[k]["est"]) and np.isfinite(run[k]["se"]), k
    assert np.isfinite(run["s1"]["panel"]["est"])
    assert 0 < run["bh_s1_s3"]["S1"] <= 1
    assert all(0 < v <= 1 for v in run["bh_measures"].values())
    m = run["magnitudes"]["h4"]
    assert np.isfinite(m["jobs"]) and np.isfinite(m["wage_bill"])
    lo, hi = m["jobs_ci95"]
    assert min(lo, hi) <= m["jobs"] <= max(lo, hi)


def test_run_all_still_refuses_before_tag():
    if P.has_tag():
        pytest.skip("tag exists")
    with pytest.raises(PermissionError):
        A.run_all()
    with pytest.raises(PermissionError):
        P.emerging_tasks()


def test_write_set_blind(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "INTERIM", tmp_path)
    key = pd.DataFrame({"item": ["i1", "i2"], "occ": ["a", "b"], "is_new": [1, 0]})
    A._write_set("h2", key, pd.Series(["T a", "T b"]), pd.Series(["x", "y"]), 0)
    b = pd.read_parquet(tmp_path / "h2_items_blind.parquet")
    assert list(b.columns) == ["item", "occ_title", "text"]
    assert "is_new" in pd.read_parquet(tmp_path / "h2_items_key.parquet")
