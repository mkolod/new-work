"""Paper 2 figures (preregistration section 14), simulated data only: the tidy files for the seven
displays are complete and well formed, and make_figures.R draws every figure headless (skipped
where R or its library is absent). Presentation only."""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_figures as F

ROOT = Path(__file__).resolve().parents[2]
FIGS = ["p2_new_title_rate", "p2_task_exposure_gap", "p2_estimates", "p2_software_placebo",
        "p2_software_industries", "p2_who_works_there", "p2_exposure_measures"]


@pytest.fixture(scope="module")
def tables():
    res, extra = F.simulated_results(perms=49, sets=100)
    return F.tidy(res, extra, A.cfg())


def test_every_table_simulated_and_nonempty(tables):
    assert set(tables) == {"fig1_points", "fig1_bands", "fig2_gaps", "fig3_estimates",
                           "fig4_placebo", "fig4_marks", "fig5_observed", "fig5_paths",
                           "fig6_composition", "fig7_measures"}
    for k, t in tables.items():
        assert len(t) and (t.source == "SIMULATED").all(), k


def test_intervals_nested(tables):
    for k in ("fig3_estimates", "fig6_composition", "fig7_measures"):
        t = tables[k]
        for a, b in (("0.5", "0.9"), ("0.9", "0.95")):
            ok = t[f"lower_{a}"].isna() | (t[f"lower_{b}"] <= t[f"lower_{a}"] + 1e-12)
            assert ok.all(), (k, a, b)
            ok = t[f"upper_{a}"].isna() | (t[f"upper_{b}"] >= t[f"upper_{a}"] - 1e-12)
            assert ok.all(), (k, a, b)


def test_fig3_rows_and_margin_units(tables):
    t = tables["fig3_estimates"].set_index("hyp")
    assert list(t.index) == ["H1", "H2", "H3", "H4a", "H4b"]
    assert (t.loc[["H1", "H2"], "panel"] == "confirmatory").all()
    assert np.allclose(t.estimate * t.delta, t.estimate_raw)


def test_fig5_segments_not_joined(tables):
    o = tables["fig5_observed"]
    sp = o[o.series == "software_publishers"]
    assert set(sp.segment) == {"pre", "post"}
    assert sp[sp.segment == "pre"].quarter.max() == "2021Q4"
    p = tables["fig5_paths"]
    assert set(p.branch) == {"trend-stationary", "random walk"}
    assert p.quarter.min() == "2020Q1"


def test_fig4_bls_reference(tables):
    m = tables["fig4_marks"]
    v = m.loc[m.kind == "bls_projection_pace", "value"].item()
    assert v == pytest.approx(6 * np.log(1995.7 / 1692.1) / 10)


def _r_ok() -> bool:
    if shutil.which("Rscript") is None or os.environ.get("CI") == "true":
        return False
    r = subprocess.run(["Rscript", "-e", "library(ggplot2); library(patchwork)"], cwd=ROOT,
                       capture_output=True, env=_env(), check=False)
    return r.returncode == 0


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    main_lib = Path.home() / "ai-labor-program" / "renv" / "library"
    if not any((ROOT / "renv" / "library").glob("*/*/*/ggplot2")) and main_lib.exists():
        env["RENV_PATHS_LIBRARY"] = str(main_lib)       # a worktree shares the main library
    return env


@pytest.mark.skipif(not _r_ok(), reason="needs R with ggplot2 (build machine)")
def test_make_figures_headless(tables, tmp_path):
    data, out = tmp_path / "data", tmp_path / "figs"
    F.write(tables, data)
    r = subprocess.run(["Rscript", "papers/p2_new_work/analysis/figures/make_figures.R",
                        str(data), str(out)], cwd=ROOT, env=_env(), capture_output=True,
                       text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stderr[-3000:]
    for n in FIGS:
        for s in (".pdf", "-light.png", "-dark.png", ".json"):
            assert (out / f"{n}{s}").stat().st_size > 0, n + s
