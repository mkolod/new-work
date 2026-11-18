"""Paper 2 v2 figures, tidy inputs (post-freeze presentation; docs/decisions.md 2026-11-11). Reads only
stored outputs: the three run records, the v1 tidy CSVs (figures/data_deviation3, data_frozen) and the
post-freeze ledger summaries (postfreeze/h2_occupations.csv). No estimation. Writes CSVs to
papers/p2_new_work/figures/v2/data/; make_figures_v2.R draws them.

Usage (from the repository root): python papers/p2_new_work/analysis/figures/v2_data.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

AN = Path("papers/p2_new_work/analysis")
OUT = Path("papers/p2_new_work/figures/v2/data")
D1 = math.log(1.25)
NAMES = {"H1": "Unmatched-response gradient, per sd", "H2": "New minus existing tasks (θ)",
         "H3": "Software unmatched responses", "H4a": "Broad software-linked group: jobs",
         "H4b": "Broad software-linked group: real pay"}
MEAS = {"eloundou_human_beta (primary)": "Human-rated β (primary)", "eloundou_gpt4_beta": "GPT-4-rated β",
        "elotask_pre2022_human_beta": "Human β, pre-2022 tasks", "aioe": "AIOE",
        "sml": "Suitability for machine learning", "webb_ai": "Webb AI patents"}
PLAC = {"webb_robot": "Placebo: Webb robot patents", "webb_software": "Placebo: Webb software patents",
        "ad_rti": "Placebo: routine task intensity", "aioe": "Placebo: AIOE (pre-generative)"}


def interval_cols(est: float, se: float, delta: float, z=stats.norm) -> dict:
    out = {"estimate": est / delta}
    for lv in (0.5, 0.9, 0.95):
        q = z.ppf(0.5 + lv / 2)
        out[f"lower_{lv}"] = (est - q * se) / delta
        out[f"upper_{lv}"] = (est + q * se) / delta
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # estimates, both runs, substantive names
    rows = []
    for run, folder in (("Corrected matcher (deviation 3)", "data_deviation3"),
                        ("Frozen run (internally frozen plan; record)", "data_frozen")):
        f = pd.read_csv(AN / "figures" / folder / "fig3_estimates.csv")
        for _, r in f.iterrows():
            if run.startswith("Frozen") and r.hyp == "H2":
                continue                                   # identical in both runs; shown once
            rows.append({**r.to_dict(), "name": NAMES[r.hyp], "run": run})
    pd.DataFrame(rows).to_csv(OUT / "estimates.csv", index=False)
    # measures and placebo treatments, deviation 3, H1 only (CR1 intervals from the stored se)
    D = yaml.safe_load((AN / "findings_deviation3.yaml").read_text())
    m = []
    h1 = D["h1"]["fepois"]
    m.append({"measure": MEAS["eloundou_human_beta (primary)"], "kind": "primary", **interval_cols(h1["est"], h1["se"], D1)})
    for k, nm in MEAS.items():
        if k.startswith("eloundou_human"):
            continue
        x = D["r12_measures"][k]
        m.append({"measure": nm, "kind": "alternative", **interval_cols(x["est"], x["se"], D1)})
    for k, nm in PLAC.items():
        x = D["placebo_treatments"][k]
        m.append({"measure": nm, "kind": "placebo", **interval_cols(x["est"], x["se"], D1)})
    pd.DataFrame(m).to_csv(OUT / "measures.csv", index=False)
    # occupation gaps with theta
    g = pd.read_csv(AN / "postfreeze" / "h2_occupations.csv")
    g.to_csv(OUT / "gaps.csv", index=False)
    th = D["h2"]["primary"]
    t = {"theta": th["est"]}
    for lv in (0.5, 0.9, 0.95):
        q = stats.t.ppf(0.5 + lv / 2, th["G"] - 1)
        t[f"lower_{lv}"], t[f"upper_{lv}"] = th["est"] - q * th["se"], th["est"] + q * th["se"]
    pd.DataFrame([t]).to_csv(OUT / "theta.csv", index=False)
    # software placebo distributions (deviation 3), renamed, no projection line
    pl = pd.read_csv(AN / "figures" / "data_deviation3" / "fig4_placebo.csv")
    mk = pd.read_csv(AN / "figures" / "data_deviation3" / "fig4_marks.csv")
    mk = mk[mk.kind == "software"]
    pl.to_csv(OUT / "placebo.csv", index=False)
    mk.to_csv(OUT / "placebo_marks.csv", index=False)
    # popsci: the gradient change in percent per sd, both runs (90/95% CR1 intervals of record)
    F = yaml.safe_load((AN / "findings.yaml").read_text())
    pp = []
    for lab, r in (("With corrected matching", D), ("Original matching", F)):
        h = r["h1"]["fepois"]
        row = {"run": lab, "estimate": 100 * (math.exp(h["est"]) - 1)}
        for lv, key in ((0.9, "ci90"), (0.95, "ci95")):
            row[f"lower_{lv}"] = 100 * (math.exp(h[key][0]) - 1)
            row[f"upper_{lv}"] = 100 * (math.exp(h[key][1]) - 1)
        row["lower_0.5"] = row["upper_0.5"] = row["estimate"]
        pp.append(row)
    pd.DataFrame(pp).to_csv(OUT / "popsci_gradient.csv", index=False)
    # v9 (docs/decisions.md 2026-11-16): the two primary outcomes in their own units, for separate panels
    es = pd.DataFrame(rows)
    pr = es[es.hyp.isin(["H1", "H2"])].copy()
    for c in ["estimate", "lower_0.5", "upper_0.5", "lower_0.9", "upper_0.9", "lower_0.95", "upper_0.95"]:
        pr[c] = pr[c] * pr["delta"]
    pr.to_csv(OUT / "primary_native.csv", index=False)
    # popsci v9: unmatched shares by matcher and year (stored counts), and what the 59 newly recorded tasks are
    sh = []
    for lab, r in (("Original matching", F), ("Corrected matching", D)):
        for y, k, n in (("2019", "K19", "N19"), ("2024", "K24", "N24")):
            sh.append({"matching": lab, "year": y, "share": 100 * r["h1"][k] / r["h1"][n]})
    pd.DataFrame(sh).to_csv(OUT / "popsci_shares.csv", index=False)
    nd = pd.read_csv(AN / "postfreeze" / "h2_novelty_dated.csv", comment="#", dtype=str)
    same = nd.same_class == "near-duplicate"
    other = (nd.other_class == "near-duplicate") & ~same
    comp = [{"group": "Returned after a gap: carried by the same occupation in an earlier release", "n": int(same.sum())},
            {"group": "Near-copy of a statement listed for another occupation", "n": int(other.sum())},
            {"group": "Related to earlier statements, no near-copy", "n": int((~same & ~other).sum())}]
    pd.DataFrame(comp).to_csv(OUT / "popsci_tasks.csv", index=False)
    # v10 diagnostic figure (docs/decisions.md 2026-11-16): matcher ladder, task funnel, restorations
    import json
    ab = json.loads((AN / "postfreeze" / "matcher_ablation.json").read_text())
    lad = []
    lab = ["Original matcher", "+ See-references", "+ backslash qualifiers", "+ education qualifiers", "+ word order (corrected)"]
    for i, st in enumerate(ab["steps"]):
        for y, k in (("2019", "share19"), ("2024", "share24")):
            lad.append({"step": lab[i], "order": i, "year": y, "share": 100 * st[k]})
    pd.DataFrame(lad).to_csv(OUT / "diag_ladder.csv", index=False)
    fl = json.loads((AN / "postfreeze" / "h2_audit.json").read_text())["flow"]
    fun = [("Statements in 2023-2026 updates", fl["statements_in_post_window_updates"]),
           ("In eligible occupations", fl["post_in_h2_half"]),
           ("Unlike the previous release", fl["post_h2_new_by_similarity"]),
           ("Incumbent-written: selected", fl["post_h2_new_incumbent"]),
           ("Left after removing the 30 returns", fl["post_h2_new_incumbent"] - 30)]
    pd.DataFrame([{"stage": a, "order": i, "n": b} for i, (a, b) in enumerate(fun)]).to_csv(OUT / "diag_funnel.csv", index=False)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
