"""Paper 2 re-check driver (src/ailabor/analysis/p2_recheck.py; dryrun/DESIGN.md section 10): the
replay reproduces the first run's stored numbers exactly, a corrupted stored number stops it, and
the power rule of DESIGN 10.1."""
import warnings

import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_dryrun as dr
from ailabor.analysis import p2_recheck as rc

warnings.filterwarnings("ignore")


@pytest.mark.parametrize("part,p1,name", [("h3", "h1", "h1_small_phi3_b3+1"),
                                          ("h4", "h4", "h4_emp_sd0.2_b+1D")])
def test_replay_matches_first_run(tmp_path, monkeypatch, part, p1, name):
    monkeypatch.setattr(dr, "OUT", tmp_path / "out")
    monkeypatch.setattr(dr, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(rc, "OUT", tmp_path / "rc")
    monkeypatch.setenv("AILABOR_LOGS", str(tmp_path / "logs"))
    dr.mc(p1, name, 3)
    path = rc.run(part, name, 3)
    g = pd.read_parquet(path)
    first = pd.read_parquet(tmp_path / "out" / f"mc_{name}.parquet")
    assert len(g) == 3
    col = "b3" if part == "h3" else "b4"
    np.testing.assert_array_equal(g[col].to_numpy(), first[col].to_numpy())
    if part == "h3":
        assert (g.n_random_m == 2000).all()
        np.testing.assert_array_equal(g.v_p3_ri.to_numpy(), first.p3_ri.to_numpy())
    else:
        assert (g.n_trip_m == 2000).all()
        assert g.b4_m.to_numpy() == pytest.approx(g.b4.to_numpy(), abs=1e-12)


def test_replay_mismatch_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(dr, "OUT", tmp_path / "out")
    monkeypatch.setattr(dr, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(rc, "OUT", tmp_path / "rc")
    monkeypatch.setenv("AILABOR_LOGS", str(tmp_path / "logs"))
    name = "h4_wage_sd0.05_b+0D"
    dr.mc("h4", name, 2)
    f = tmp_path / "out" / f"mc_{name}.parquet"
    g = pd.read_parquet(f)
    g.loc[1, "b4"] += 1e-9
    g.to_parquet(f)
    with pytest.raises(rc.ReplayMismatch):
        rc.run("h4", name, 2)


def test_power_rule():
    lo = np.full(100, -1.0)
    hi = np.full(100, 1.0)
    r = rc.power_rule(lo, hi, 1.5)          # every interval shifted by 1.5 excludes 0
    assert r["usable"] and r["power_plus"]["rate"] == 1.0
    r = rc.power_rule(lo, hi, 0.5)
    assert not r["usable"] and r["power_minus"]["rate"] == 0.0
    lo2 = np.r_[np.full(79, -1.0), np.full(21, -3.0)]
    hi2 = -lo2
    assert not rc.power_rule(lo2, hi2, 1.5)["usable"]      # 0.79 < 0.80
