"""Paper 2, post-freeze equivalence sensitivity (docs/decisions.md, 2026-11-12): the title gradient's
two-sample PPML (binomial form, as registered) with CR1 standard errors clustered by SOC major group instead of
occupation, 90% intervals with normal and t(G-1) critical values, both matchers (frozen matcher in memory,
checked against K19/K24), and the margin translated into absolute changes of the unmatched share per sd at
the corrected mean share. Writes equiv_group.json; prints aggregates only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/equiv_group.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import special, stats

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent
D = math.log(1.25)


def counts():
    R, _ = P.reference_editions()
    out = {}
    for y in (2019, 2024):
        wi = P.writeins(y).assign(code=lambda d, y=y: A._units(d.code, y))
        out[y] = T.count_new_titles(wi, T.TitleIndex(A._index_on_units(R[y])), "exact")
    return out


def fit(label: str) -> dict:
    lay = P.h1_layout_real()
    t = counts()
    w = A.wide(t[2019], t[2024], lay)
    K = (w.k0 + w.k1).to_numpy(float)
    keep = (K > 0) & (w.n0.to_numpy() > 0) & (w.n1.to_numpy() > 0)
    d = w[keep]
    off = np.log(d.n1.to_numpy(float) / d.n0.to_numpy(float))
    X = d[["E"]].to_numpy(float)
    f = est.binom_fit(K[keep], d.k1.to_numpy(float), off, X)
    b = f["coef"]
    Z = np.column_stack([np.ones(len(d)), X])
    p = special.expit(off + Z @ b)
    H = (Z * (K[keep] * p * (1 - p))[:, None]).T @ Z
    s = Z * (d.k1.to_numpy(float) - K[keep] * p)[:, None]
    g = d.major.astype(str).to_numpy()
    groups = np.unique(g)
    S = np.vstack([s[g == gg].sum(0) for gg in groups])
    G, N, k = len(groups), 2 * len(d), Z.shape[1] + 1
    Hi = np.linalg.inv(H)
    V = G / (G - 1) * (N - 1) / (N - k) * Hi @ (S.T @ S) @ Hi
    se_g = float(math.sqrt(V[1, 1]))
    beta = float(b[1])
    zc, tc = stats.norm.ppf(0.95), stats.t.ppf(0.95, G - 1)
    mean_share = float((w.k0.sum() + w.k1.sum()) / (w.n0.sum() + w.n1.sum()))
    return {"matcher": label, "K19": int(w.k0.sum()), "K24": int(w.k1.sum()), "est": beta,
            "se_occ": float(math.sqrt(f["vcov"][1, 1])), "se_group": se_g, "groups": int(G),
            "ci90_group_normal": (beta - zc * se_g, beta + zc * se_g),
            "ci90_group_t": (beta - tc * se_g, beta + tc * se_g),
            "inside_margin_normal": bool(-D < beta - zc * se_g and beta + zc * se_g < D),
            "inside_margin_t": bool(-D < beta - tc * se_g and beta + tc * se_g < D),
            "mean_unmatched_share": mean_share,
            "margin_abs_share_change_per_sd": (mean_share * (math.exp(-D) - 1), mean_share * (math.exp(D) - 1)),
            "estimate_abs_share_change_per_sd": mean_share * (math.exp(beta) - 1)}


def main() -> None:
    out = {"label": "post-freeze equivalence sensitivity (docs/decisions.md 2026-11-12)", "fits": [fit("deviation3")]}
    T.index_forms = lambda title: [str(title)]
    T.match_key = lambda norm: norm
    out["fits"].append(fit("frozen"))
    (HERE / "equiv_group.json").write_text(json.dumps(out, indent=1))
    for f in out["fits"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()})


if __name__ == "__main__":
    main()
