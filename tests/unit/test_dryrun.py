"""Paper 2 dry-run driver (src/ailabor/analysis/p2_dryrun.py): scenario registry and seeds, the
compute guard, and a three-replication pass of every part through mc() and summarize() on
simulated data (the full run is scheduled by the author)."""
import warnings

import numpy as np
import pytest

from ailabor.analysis import p2_dryrun as dr

warnings.filterwarnings("ignore")

# mc() calls the author's memory guard (mem_check) before every replication and stops below
# MIN_MEM_GB of MemAvailable; a machine with less memory (a GitHub-hosted runner) cannot run it
needs_mem = pytest.mark.skipif(
    dr.mem_available_gb() < dr.MIN_MEM_GB,
    reason=f"MemAvailable below the p2 dry-run guard's {dr.MIN_MEM_GB:.0f} GB")


def test_scenarios_and_seeds_unique():
    names = [s["name"] for p in dr.SCENARIOS.values() for s in p]
    seeds = [tuple(s["seed"]) for p in dr.SCENARIOS.values() for s in p]
    assert len(set(names)) == len(names) and len(set(seeds)) == len(seeds)
    assert len(dr.SCENARIOS["h1"]) == 36 and len(dr.SCENARIOS["h2"]) == 42
    assert len(dr.SCENARIOS["h4"]) == 20 and len(dr.SCENARIOS["s5"]) == 10


def test_guard_refuses_low_memory(monkeypatch):
    monkeypatch.setattr(dr, "mem_available_gb", lambda: 10.0)
    with pytest.raises(dr.ComputeRuleError):
        dr.check_compute(dr.CORE)
    with pytest.raises(dr.MemoryStop):
        dr.mem_check()


def test_guard_refuses_too_few_idle(monkeypatch):
    busy = {c: (0, 100) for c in range(20)}
    calls = iter([busy, {c: (0, 200) for c in range(20)}])    # every core 100% busy
    monkeypatch.setattr(dr, "_cpu_times", lambda: next(calls))
    monkeypatch.setattr(dr.time, "sleep", lambda s: None)
    with pytest.raises(dr.ComputeRuleError):
        dr.check_compute(dr.CORE)


@needs_mem
@pytest.mark.parametrize("part,name", [("h1", "h1_small_phi1_b1+0D"),
                                       ("h2", "h2_n100_k0.4_th-0.20"),
                                       ("h4", "h4_wage_sd0.05_b+0D"),
                                       ("s5", "s5_ts_b+1D")])
def test_mc_and_summarize(tmp_path, monkeypatch, part, name):
    monkeypatch.setattr(dr, "OUT", tmp_path / "out")
    monkeypatch.setattr(dr, "LOGS", tmp_path / "logs")
    dr.mc(part, name, 3)
    rec = dr.summarize(tmp_path / "out", tmp_path / "rep")
    r = rec["scenarios"][name]
    assert r["reps"] == 3
    assert (tmp_path / "rep" / "summary.json").exists()


@needs_mem
def test_mc_is_reproducible(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(dr, "LOGS", tmp_path / "logs")
    for k in ("a", "b"):
        monkeypatch.setattr(dr, "OUT", tmp_path / k)
        dr.mc("h2", "h2_n300_k0.8_th+0.05", 4)
    a = pd.read_parquet(tmp_path / "a" / "mc_h2_n300_k0.8_th+0.05.parquet")
    b = pd.read_parquet(tmp_path / "b" / "mc_h2_n300_k0.8_th+0.05.parquet")
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a.th_prim).all()
