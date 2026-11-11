"""Paper 2, deviation 5 / post-freeze item P4 (docs/decisions.md, 2026-11-11): the joint pre/post
coefficients and covariance for the relative-magnitude bounds. A stacked three-sample PPML (pyfixest
fepois; k ~ E x 1[2009] + E x 1[2024] | occupation + sample, offset log n, CR1 by occupation, 2019 the
reference) on the H1 units, with 50 fresh allocation draws of the 2009 counts combined by Rubin's
rules. Run for the deviation-3 matcher (the current code) and the frozen matcher (p2_text.index_forms
and match_key set to the identity in memory; checked against the frozen K19 and K24). Prints and
writes aggregates only (coefficients, covariances, counts); no title text.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/honest_fit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent
D_DRAWS = 50


def exact_counts() -> dict:
    R, _ = P.reference_editions()
    out = {}
    for y in (2009, 2019, 2024):
        wi = P.writeins(y).assign(code=lambda d, y=y: A._units(d.code, y))
        idx = T.TitleIndex(A._index_on_units(R[y]))
        out[y] = T.count_new_titles(wi, idx, "exact")
    return out


def stacked(w: pd.DataFrame, a09: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    parts = [pd.DataFrame({"occ": a09.index, "t": 2009, "k": a09.k.to_numpy(), "n": a09.n.to_numpy()}),
             pd.DataFrame({"occ": w.index, "t": 2019, "k": w.k0.to_numpy(), "n": w.n0.to_numpy()}),
             pd.DataFrame({"occ": w.index, "t": 2024, "k": w.k1.to_numpy(), "n": w.n1.to_numpy()})]
    d = pd.concat(parts, ignore_index=True)
    d = d.merge(w[["E"]], left_on="occ", right_index=True)
    d = d[d.n > 0]
    d = d[d.groupby("occ").k.transform("sum") > 0]
    d["E09"] = d.E * (d.t == 2009)
    d["E24"] = d.E * (d.t == 2024)
    d["log_n"] = np.log(d.n)
    m = pf.fepois("k ~ E09 + E24 | occ + t", data=d, offset="log_n", vcov={"CRV1": "occ"})
    b = m.coef()[["E09", "E24"]].to_numpy()
    V = m._vcov
    names = list(m.coef().index)
    ix = [names.index("E09"), names.index("E24")]
    return b, np.asarray(V)[np.ix_(ix, ix)]


def run(label: str) -> dict:
    c = A.cfg()
    lay = P.h1_layout_real()
    t = exact_counts()
    w = A.wide(t[2019], t[2024], lay)
    shares = P.pums_persons(2019).groupby("OCCP").PWGTP.sum()
    shares.index = A._units(pd.Series(shares.index, index=shares.index), 2019).values
    xw = P.xwalk_2009(shares.groupby(level=0).sum())
    c09 = t[2009].rename(columns={"code": "code02"})
    al = est.Allocator(xw[xw.occ.isin(w.index)], list(w.index))
    rng = np.random.default_rng([20261111, 5])
    bs, Vs = [], []
    for _ in range(D_DRAWS):
        a = al.draw(c09, rng).set_index("occ")
        b, V = stacked(w, a)
        bs.append(b); Vs.append(V)
    bs, Vs = np.array(bs), np.array(Vs)
    bbar = bs.mean(0)
    W = Vs.mean(0)
    Bv = np.cov(bs.T, ddof=1)
    V = W + (1 + 1 / D_DRAWS) * Bv
    return {"matcher": label, "K19": int(w.k0.sum()), "K24": int(w.k1.sum()),
            "N19": int(w.n0.sum()), "N24": int(w.n1.sum()), "units": int(len(w)),
            "draws": D_DRAWS, "b2009": float(bbar[0]), "b2024": float(bbar[1]),
            "V": V.tolist(), "V_within": W.tolist(), "V_between": Bv.tolist(),
            "allocation_draws_seed": [20261111, 5], "inference": c["inference"]["rr_mbar"]}


def main() -> None:
    out = {"label": "deviation 5 (post-freeze), docs/decisions.md 2026-11-11", "fits": []}
    out["fits"].append(run("deviation3"))
    T.index_forms = lambda title: [str(title)]          # frozen matcher, in memory only
    T.match_key = lambda norm: norm
    out["fits"].append(run("frozen"))
    for f in out["fits"]:
        print(f["matcher"], "K19", f["K19"], "K24", f["K24"], "b2009", round(f["b2009"], 5),
              "b2024", round(f["b2024"], 5))
    (HERE / "honest_fit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
