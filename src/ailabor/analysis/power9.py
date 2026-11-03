"""Paper 2: the power report of rule 9 (docs/econometrics_standards.md; author decision
2026-10-29) from the STORED replications of the full dry run (data/interim/p2/dryrun/mc_*.parquet),
without new simulations. Reporting only: no scenario, seed, criterion or label rule changes.
Writes power9.json beside summary.json.

Per confirmatory test (H1, H2; Holm over the two) and the randomisation tests (H3, H4):
- 9.1 power curve at 0, 1/2, 1, 3/2, 2 x Delta with binomial Monte Carlo SEs.
  H1 (permutation test of record, 999 draws): planted cells 0, +-Delta, +-2Delta; 1/2 and 3/2 Delta
  by the shift method on the CR1 normal test (estimate - truth + s, se fixed), labelled an
  approximation, with the CR1 test at the planted cells beside it.
  H3, H4: exact by shifting the inverted randomisation interval (the placebo distribution does not
  move with beta; `p2_dryrun._shift_power`'s argument). H4 in estimand units, beta4 + J_g (the
  aggregation term; reporting correction 2026-11-02, DESIGN.md 10.4).
  H2: planted theta 0, +-0.05, +-0.10, +-0.20 (0, 1/2, 1, 2 Delta); 3/2 Delta not planted.
- 9.2 label probabilities (section 2, `p2_estimators.label`). H1 and H2 at Holm's best case
  (p) and worst case (2p); equivalence ('no difference of practical size') at 0. H3 has no stored
  90% interval, so its equivalence label is not computable here (reported as missing).
- 9.3 type S and type M at 1/2 Delta and Delta.
- 9.4 median 90% and 95% interval widths in units of Delta.
- 9.5 stress: phi = 3 and the small layout (H1, H3), kappa = 0.4 and n = 100 (H2), the larger
  residual sd (H4).
- 9.6 family power: Holm over H1 and H2 with both at +Delta, pairing replication r of the H1
  (large, phi 1) and H2 (n 300, kappa 0.6) cells; independent simulations, labelled.
- 9.7 does not apply (no forecast test).

    python -m ailabor.analysis.p2_power9
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_dryrun as DR
from ailabor.analysis import p2_estimators as est

GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
Z90, Z95 = stats.norm.ppf(0.95), stats.norm.ppf(0.975)
NOD = "no difference of practical size"
D_H2 = 0.10
D_H4 = {"emp": 0.05, "wage": 0.03}


def _rate(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    p = float(x.mean()) if n else float("nan")
    return {"rate": p, "mcse": float(np.sqrt(p * (1 - p) / n)) if n else float("nan"), "n": n}


def _shares(lab) -> dict:
    s = pd.Series(list(lab))
    n = len(s)
    return {k: {"rate": float(v), "mcse": float(np.sqrt(v * (1 - v) / n))}
            for k, v in s.value_counts(normalize=True).items()}


def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DR.OUT / f"mc_{name}.parquet")


def _sm(est_: np.ndarray, det: np.ndarray, s: float) -> dict:
    if not det.any():
        return {"n_detect": 0}
    e = est_[det]
    return {"n_detect": int(det.sum()), "type_s": _rate(np.sign(e) != np.sign(s)),
            "type_m_median": float(np.median(e / s))}


def h1(size: str, phi: str) -> dict:
    D = DR.D1
    pre = f"h1_{size}_phi{phi}_b1"
    planted = {"+0Delta": f"{pre}+0D", "+1Delta": f"{pre}+1D", "-1Delta": f"{pre}-1D",
               "+2Delta": f"{pre}+2D", "-2Delta": f"{pre}-2D"}
    out = {"planted": {}, "shift_approx_cr1": {}}
    for k, nm in planted.items():
        g = _load(nm)
        tr = float(DR.scenario("h1", nm)["beta1"])
        row = {"reject_perm": _rate(g.p1_perm <= 0.05), "reject_cr1": _rate(g.p1 < 0.05)}
        for mult in (1, 2):
            row[f"labels_p_x{mult}"] = _shares(
                est.label(min(1.0, p * mult), (lo, hi), D)
                for p, lo, hi in zip(g.p1_perm, g.lo90_1, g.hi90_1, strict=True))
        if tr != 0:
            row["type_sm_perm"] = _sm(g.b1.to_numpy(), (g.p1_perm <= 0.05).to_numpy(), tr)
        out["planted"][k] = row
    g0 = _load(planted["+0Delta"])
    e0, se0 = g0.b1.to_numpy(float), g0.se1.to_numpy(float)
    for m in GRID:
        for sg in ((1,) if m == 0 else (1, -1)):
            s = sg * m * D
            e = e0 + s
            p = 2 * stats.norm.sf(np.abs(e / se0))
            row = {"reject_cr1": _rate(p < 0.05), "reject_cr1_holm_worst": _rate(2 * p < 0.05),
                   "labels_p_x2": _shares(est.label(min(1, 2 * pp), (a - Z90 * q, a + Z90 * q), D)
                                          for pp, a, q in zip(p, e, se0, strict=True))}
            if m in (0.5, 1.0):
                row["type_sm"] = _sm(e, p < 0.05, s)
            out["shift_approx_cr1"][f"{sg * m:+g}Delta"] = row
    out["width_delta"] = {"median_w90": float(np.median(g0.hi90_1 - g0.lo90_1) / D),
                          "median_w95": float(np.median(g0.hi95_1 - g0.lo95_1) / D)}
    return out


def ri_curve(g0: pd.DataFrame, est_col: str, lo: str, hi: str, D: float,
             lo90: str | None = None, hi90: str | None = None, offset: float = 0.0) -> dict:
    """Exact shift of the inverted randomisation interval (the placebo distribution is fixed).
    offset: the estimand of the null replications (H4: the aggregation term J_g, DESIGN.md 10.4;
    0 elsewhere); the grid is in estimand units, so each replication is shifted by s - offset."""
    b = g0[est_col].to_numpy(float) - offset
    L, H = g0[lo].to_numpy(float) - offset, g0[hi].to_numpy(float) - offset
    out = {"power": {}, "labels": {}, "type_sm": {}}
    for m in GRID:
        for sg in ((1,) if m == 0 else (1, -1)):
            s = sg * m * D
            det = (L + s > 0) | (H + s < 0)
            key = f"{sg * m:+g}Delta"
            out["power"][key] = _rate(det)
            if lo90:
                l9 = g0[lo90].to_numpy(float) - offset + s
                h9 = g0[hi90].to_numpy(float) - offset + s
                out["labels"][key] = _shares(
                    "detected" if d else (NOD if (-D < a and c < D) else "inconclusive")
                    for d, a, c in zip(det, l9, h9, strict=True))
            if m in (0.5, 1.0):
                out["type_sm"][key] = _sm(b + s, det, s)
    if not lo90:
        out["labels"] = "not computable: no 90% randomisation interval stored for this test"
    out["width_delta"] = {"median_w95": float(np.nanmedian(H - L) / D)}
    if lo90:
        out["width_delta"]["median_w90"] = float(np.nanmedian(g0[hi90] - g0[lo90]) / D)
    out["nan_share"] = float(np.mean(~np.isfinite(b)))
    return out


def h2(n: int, k: float) -> dict:
    out = {}
    for nm in ("prim", "all"):
        row = {}
        for th, key in ((0.0, "+0Delta"), (0.05, "+0.5Delta"), (-0.05, "-0.5Delta"),
                        (0.10, "+1Delta"), (-0.10, "-1Delta"), (0.20, "+2Delta"),
                        (-0.20, "-2Delta")):
            g = _load(f"h2_n{n}_k{k:g}_th{th:+.2f}")
            p = g[f"p_{nm}"].to_numpy(float)
            r = {"reject": _rate(p < 0.05), "reject_holm_worst": _rate(2 * p < 0.05)}
            for mult in (1, 2):
                r[f"labels_p_x{mult}"] = _shares(
                    est.label(min(1, pp * mult), (a, b), D_H2 * k)
                    for pp, a, b in zip(p, g[f"lo90_{nm}"], g[f"hi90_{nm}"], strict=True))
            if abs(th) in (0.05, 0.10):
                r["type_sm_vs_rated_truth"] = _sm(g[f"th_{nm}"].to_numpy(float), p < 0.05,
                                                  float(g[f"theta_rated_{nm}"].iloc[0]))
            if th == 0:
                row["width_rated_units_over_kappa_delta"] = {
                    "median_w90": float(np.median(g[f"hi90_{nm}"] - g[f"lo90_{nm}"]) / (k * D_H2)),
                    "median_w95": float(np.median(g[f"hi95_{nm}"] - g[f"lo95_{nm}"]) / (k * D_H2))}
            row[key] = r
        out[nm] = row
    out["note"] = ("labels use the margin in rated units, kappa x Delta (the estimand is "
                   "kappa x theta; DESIGN.md section 2); 3/2 Delta not planted")
    return out


def family() -> dict:
    a = _load("h1_large_phi1_b1+1D")
    b = _load("h2_n300_k0.6_th+0.10")
    n = min(len(a), len(b))
    P = np.column_stack([a.p1_perm.to_numpy()[:n], b.p_prim.to_numpy()[:n]])
    adj = np.vstack([est.holm(p) for p in P])
    det = adj < 0.05
    return {"H1_large_phi1_and_H2_n300_k0.6_both_at_Delta": {
        "at_least_one": _rate(det.any(1)), "both": _rate(det.all(1)), "n": n,
        "note": "independent simulations paired by replication index"}}


def main() -> None:
    res = {"H1": {f"{s}_phi{f}": h1(s, f) for s in ("large", "small") for f in ("1", "3")},
           "H3": {}, "H4": {}, "H2": {}}
    for s in ("large", "small"):
        for f in ("1", "3"):
            g0 = _load(f"h1_{s}_phi{f}_b1+0D")
            res["H3"][f"{s}_phi{f}"] = ri_curve(g0, "b3", "lo95_3", "hi95_3", DR.D1)
    for o, sds in (("emp", ("0.1", "0.2")), ("wage", ("0.05", "0.1"))):
        for sd in sds:
            g0 = _load(f"h4_{o}_sd{sd}_b+0D")
            J = DR.h4_J(DR.scenario("h4", f"h4_{o}_sd{sd}_b+0D"))
            res["H4"][f"{o}_sd{sd}"] = ri_curve(g0, "b4", "lo95", "hi95", D_H4[o], "lo90", "hi90",
                                                offset=J)
            res["H4"][f"{o}_sd{sd}"]["J_g"] = J
    for n in (300, 100):
        for k in (0.4, 0.6, 0.8):
            res["H2"][f"n{n}_k{k:g}"] = h2(n, k)
    res["stress_power_at_plus_Delta"] = {
        "H1_perm": {k: v["planted"]["+1Delta"]["reject_perm"] for k, v in res["H1"].items()},
        "H3": {k: v["power"]["+1Delta"] for k, v in res["H3"].items()},
        "H4": {k: v["power"]["+1Delta"] for k, v in res["H4"].items()},
        "H2_prim": {k: v["prim"]["+1Delta"]["reject"] for k, v in res["H2"].items()}}
    res["family"] = family()
    res["note"] = __doc__.split("\n\n")[0]
    DR.REPORT.mkdir(parents=True, exist_ok=True)
    (DR.REPORT / "power9.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", DR.REPORT / "power9.json")


if __name__ == "__main__":
    main()
