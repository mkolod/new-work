"""Paper 2 deviation 2: aggregate_units pools every year the panel carries, so robustness 11's
May 2024 end point (emp24/wage24) is not dropped. Fails on the frozen 07/13/19/25 list."""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_estimators as est


def panel(years):
    rng = np.random.default_rng(3)
    d = {"emp21": rng.uniform(1, 5, 4), "E": rng.uniform(0, 1, 4)}
    for y in years:
        d[f"emp{y}"] = rng.uniform(10, 100, 4)
        d[f"wage{y}"] = rng.uniform(20, 80, 4)
    return pd.DataFrame(d, index=list("abcd"))


def test_may2024_end_point_is_pooled():
    df = panel(("13", "19", "24"))
    g = est.aggregate_units(df, ["a", "b", "c"], "G")
    sub = df.loc[["a", "b", "c"]]
    assert g.emp24 == pytest.approx(sub.emp24.sum())
    assert g.wage24 == pytest.approx(np.average(sub.wage24, weights=sub.emp24))
    ld = est.long_differences(g.to_frame().T.astype(float), "emp", "19", "24")
    assert np.isfinite(ld.select_dtypes("number").to_numpy()).all()


def test_main_years_unchanged():
    df = panel(("07", "13", "19", "25"))
    g = est.aggregate_units(df, ["b", "d"], "G")
    assert set(k for k in g.index if k[:3] in ("emp", "wag")) == {
        f"{v}{y}" for v in ("emp", "wage") for y in ("07", "13", "19", "21", "25")} - {"wage21"}
    assert g.emp21 == pytest.approx(df.loc[["b", "d"]].emp21.sum())
