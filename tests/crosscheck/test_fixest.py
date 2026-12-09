"""Cross-checks for the paper (preregistration/new_work.md sections 6.1-6.3, 7, 8, 13) on
simulated data:

- H1/H3 PPML: pyfixest fepois and the fast binomial form against R fixest::fepois (estimate and
  CR1-by-occupation se);
- H2: the within gap's CR3 against R clubSandwich vcovCR(type = "CR3") on a plm within model,
  with CR2 (Bell-McCaffrey, Satterthwaite df) reported beside it as the preregistered reference;
- S5 pretest: statsmodels ADF and KPSS statistics against R urca ur.df / ur.kpss.
"""
import json
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller, kpss

from ailabor.analysis import estimators as est
from ailabor.analysis import sim as sim

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
def _r_packages_ok() -> bool:
    """True when Rscript, run from the repository (so renv activates), can load every package used here."""
    if shutil.which("Rscript") is None:
        return False
    pk = 'c("fixest", "plm", "clubSandwich", "urca", "jsonlite")'
    r = subprocess.run(["Rscript", "-e", f"quit(status = as.integer(!all(sapply({pk}, requireNamespace, quietly = TRUE))))"],
                       cwd=ROOT, capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(os.environ.get("CI") == "true" or not _r_packages_ok(),
                                reason="needs R with fixest, plm, clubSandwich, urca and jsonlite (run renv::restore() first)")

R_PPML = """
suppressPackageStartupMessages({library(fixest); library(jsonlite)})
setFixest_nthreads(1)
a <- commandArgs(trailingOnly = TRUE)
d <- read.csv(a[1])
m <- fepois(k ~ E_post + S_post | occ + t, data = d, offset = ~log(n), cluster = ~occ)
write_json(list(b = unname(coef(m)), se = unname(se(m)), n = nobs(m)), a[2], digits = NA)
"""

R_CR = """
suppressPackageStartupMessages({library(plm); library(clubSandwich); library(jsonlite)})
a <- commandArgs(trailingOnly = TRUE)
d <- read.csv(a[1])
d$id <- ave(seq_len(nrow(d)), d$occ, FUN = seq_along)
p <- pdata.frame(d, index = c("occ", "id"))
m <- plm(x ~ is_new, data = p, model = "within", effect = "individual")
v3 <- vcovCR(m, cluster = p$occ, type = "CR3")
v2 <- vcovCR(m, cluster = p$occ, type = "CR2")
t2 <- coef_test(m, vcov = v2, test = "Satterthwaite")
write_json(list(b = unname(coef(m)), se3 = sqrt(v3[1, 1]), se2 = sqrt(v2[1, 1]),
                df2 = t2$df_Satt, p2 = t2$p_Satt), a[2], digits = NA, auto_unbox = TRUE)
"""

R_UR = """
suppressPackageStartupMessages({library(urca); library(jsonlite)})
a <- commandArgs(trailingOnly = TRUE)
y <- read.csv(a[1])$y
adf <- ur.df(y, type = "trend", lags = 2, selectlags = "Fixed")
kp <- ur.kpss(y, type = "tau", lags = "short")
write_json(list(adf = unname(adf@teststat[1]), kpss = unname(kp@teststat),
                kpss_lag = kp@lag), a[2], digits = NA, auto_unbox = TRUE)
"""


def _r(script: str, tmp: Path, df: pd.DataFrame) -> dict:
    (tmp / "s.R").write_text(script)
    df.to_csv(tmp / "d.csv", index=False)
    subprocess.run(["Rscript", str(tmp / "s.R"), str(tmp / "d.csv"), str(tmp / "o.json")],
                   cwd=ROOT, check=True, capture_output=True)
    return json.loads((tmp / "o.json").read_text())


@pytest.mark.parametrize("seed", [1, 2])
def test_ppml_against_fixest(tmp_path, seed):
    lay = sim.h1_layout(2, "large")
    out = sim.h1_outcome(lay, 0.2, 0.4, 3.0, np.random.default_rng(seed))
    long = sim.h1_long(lay, out)
    d = long.assign(E_post=long.E * (long.t == 2024), S_post=long.S * (long.t == 2024))
    r = _r(R_PPML, tmp_path, d[["occ", "t", "k", "n", "E_post", "S_post"]])
    w = sim.h1_wide(lay, out["k19"], lay.n[2019], out["k24"], lay.n[2024])
    fast = est.ppml_twosample(w, ["E", "S"])
    py = est.ppml_fepois(long, ["E", "S"], 2024)
    for j, t in enumerate(["E", "S"]):
        assert fast[t]["est"] == pytest.approx(r["b"][j], abs=1e-6)
        assert py[t]["est"] == pytest.approx(r["b"][j], abs=1e-6)
        assert fast[t]["se"] == pytest.approx(r["se"][j], rel=1e-4)
        assert py[t]["se"] == pytest.approx(r["se"][j], rel=1e-4)


@pytest.mark.parametrize("seed", [3, 4])
def test_within_gap_against_clubsandwich(tmp_path, seed):
    lay = sim.h2_layout(100)
    o = sim.h2_outcome(lay, sim.h2_shift_for(lay, -0.1), 0.6, np.random.default_rng(seed))
    y, new, occ = sim.h2_arrays(lay, o, True)
    f = est.within_gap(y, new, occ)
    d = pd.DataFrame({"x": y, "is_new": new, "occ": occ})
    # occupations without variation in New are absorbed and contribute nothing
    keep = d.groupby("occ").is_new.transform("nunique") == 2
    r = _r(R_CR, tmp_path, d[keep])
    assert f["est"] == pytest.approx(r["b"], abs=1e-10)
    # clubSandwich CR3 is the jackknife sum of squares with no small-sample factor; our CR3
    # (pyfixest's scaling) is that times G/(G-1) x (N-1)/(N-2)
    G, N = f["G"], f["N"]
    assert f["se"] == pytest.approx(r["se3"] * np.sqrt(G / (G - 1) * (N - 1) / (N - 2)),
                                    rel=1e-6)
    # CR2 (the preregistered R reference) is reported beside, within 10% of CR3 here
    assert 0.85 < r["se2"] / f["se"] < 1.05


def test_unit_root_stats_against_urca(tmp_path):
    y = sim.s5_series("rw", 0.0, np.random.default_rng(5)).iloc[:40].to_numpy()
    r = _r(R_UR, tmp_path, pd.DataFrame({"y": y}))
    adf = adfuller(y, maxlag=2, regression="ct", autolag=None)[0]
    k = kpss(y, regression="ct", nlags=int(r["kpss_lag"]))[0]
    assert adf == pytest.approx(r["adf"], rel=1e-8)
    assert k == pytest.approx(r["kpss"], rel=1e-6)
