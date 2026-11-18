"""Paper 2, post-freeze items P1 and P3 (docs/decisions.md, 2026-11-11): equivalence tests from the
stored estimates and standard errors, prospective equivalence power at a true value of zero, and the
analytic measurement-error sensitivity of the title gradient. No estimation: every input is a stored
value of the run records. Writes equivalence.json beside this file.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/equivalence.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
AN = HERE.parent
DELTA_H1 = math.log(1.25)
DELTA_H2 = 0.10


def tost_z(b: float, se: float, d: float) -> dict:
    lo = 1 - stats.norm.cdf((b + d) / se)       # H0: beta <= -d
    hi = stats.norm.cdf((b - d) / se)           # H0: beta >= +d
    power0 = max(0.0, 2 * stats.norm.cdf((d - stats.norm.ppf(0.95) * se) / se) - 1)
    return {"est": b, "se": se, "delta": d, "p_lower": lo, "p_upper": hi, "p_tost": max(lo, hi),
            "power_at_0": power0, "approx_detection_mde": 2.8 * se}


def tost_t(b: float, se: float, d: float, df: int) -> dict:
    lo = stats.t.sf((b + d) / se, df)
    hi = stats.t.cdf((b - d) / se, df)
    tc = stats.t.ppf(0.95, df)
    half = d - tc * se                          # equivalence region for the estimate, se held fixed
    power0 = max(0.0, 2 * stats.t.cdf(half / se, df) - 1) if half > 0 else 0.0
    return {"est": b, "se": se, "delta": d, "df": df, "p_lower": lo, "p_upper": hi,
            "p_tost": max(lo, hi), "acceptance_halfwidth": half, "power_at_0": power0,
            "approx_detection_mde": 2.8 * se}


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main() -> None:
    F = yaml.safe_load((AN / "findings.yaml").read_text())
    D = yaml.safe_load((AN / "findings_deviation3.yaml").read_text())
    res: dict = {"label": "post-freeze (P1, P3; docs/decisions.md 2026-11-11); registered procedure stays the record"}
    for tag, r in (("frozen", F), ("deviation3", D)):
        h1 = r["h1"]["fepois"]
        h2 = r["h2"]["primary"]
        a = tost_z(h1["est"], h1["se"], DELTA_H1)
        b = tost_t(h2["est"], h2["se"], DELTA_H2, int(h2["G"]) - 1)
        hp = holm([a["p_tost"], b["p_tost"]])
        a["p_tost_holm"], b["p_tost_holm"] = hp
        res[tag] = {"h1": a, "h2": b}
    # P3: analytic measurement-error sensitivity on the deviation-3 estimate and its 90% interval
    h1 = D["h1"]["fepois"]
    rows = []
    for s in (0.1, 0.25, 0.5, 1.0):
        for g in (-0.02, 0.0, 0.02):
            f = lambda x: (x - (1 - s) * g) / s
            rows.append({"genuine_share": s, "false_gradient_change": g, "beta_g": f(h1["est"]),
                         "beta_g_lo90": f(h1["ci90"][0]), "beta_g_hi90": f(h1["ci90"][1])})
    res["measurement_error"] = {
        "model": "observed share r = g + f; beta_obs ~= s*beta_g + (1-s)*gamma, s = g/(g+f)",
        "rows": rows,
        "illustration": {"genuine_from": 0.05, "genuine_to": 0.06, "false": 0.45,
                         "observed_change_pct": 100 * (0.51 / 0.50 - 1),
                         "genuine_change_pct": 100 * (0.06 / 0.05 - 1)}}
    (HERE / "equivalence.json").write_text(json.dumps(res, indent=1))
    print("wrote equivalence.json")


if __name__ == "__main__":
    main()
