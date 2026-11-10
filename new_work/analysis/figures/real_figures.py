"""Paper 2 figures from the frozen run (preregistration section 14). Presentation only: every
estimate, interval and placebo draw is read from findings.yaml (and robustness 11 is not drawn);
the per-unit counts and H2 item scores the figures also need are rebuilt with the frozen
loaders, as run_all builds them. Figure 1's 2009 points: the 2009 counts are on 2002 codes and
run_all allocates them to units by random draws (section 8); the figure shows the mean of 50
draws (seed SEED), a display choice, not a result.

Run: PYTHONPATH=src python papers/p2_new_work/analysis/figures/real_figures.py <data_dir> <fig_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_figures as F
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T


def extra_inputs(c: dict) -> dict:
    lay = P.h1_layout_real()
    t = A.titles()
    w = A.wide(t[("exact", 2019)], t[("exact", 2024)], lay)
    shares = P.pums_persons(2019).groupby("OCCP").PWGTP.sum()
    shares.index = A._units(pd.Series(shares.index, index=shares.index), 2019).values
    xw = P.xwalk_2009(shares.groupby(level=0).sum())
    c09 = t[("exact", 2009)].rename(columns={"code": "code02"})
    draws = A.pre_draws(c09, xw, w, np.random.default_rng(A.SEED), 50)
    k09 = pd.DataFrame({"k": sum(d.k0 for d in draws) / len(draws),
                        "n": sum(d.n0 for d in draws) / len(draws), "E": w.E})
    items = pd.read_parquet(A.INTERIM / "h2_items_key.parquet")
    d = items.merge(A._ratings("h2")[["item", "score"]], on="item")
    s = T.h2_sample(d[d.is_new == 1], d[d.is_new == 0], primary=True)
    # comparators carry no window; fig2 groups by window, so each takes the window of the new
    # tasks in its occupation (theta itself is within occupation)
    win = s[s.is_new == 1].groupby("occ").window.first()
    s = s.assign(window=s.window.where(s.is_new == 1, s.occ.map(win)))
    s5s = A.s5_series(P.qcew_long(), P.cpi_quarterly(), c)
    return {"w": w, "k09": k09, "h2_items": s, "s5_series": s5s, "source": "REAL"}


def main(data_dir: str, fig_dir: str) -> None:
    c = A.cfg()
    res = yaml.safe_load((A.OUT / (sys.argv[3] if len(sys.argv) > 3 else "findings.yaml")).read_text())
    F.write(F.tidy(res, extra_inputs(c), c), Path(data_dir))
    from ailabor.utils.figures import draw
    draw("papers/p2_new_work/analysis/figures/make_figures.R", Path(data_dir), fig_dir)


if __name__ == "__main__":
    main(*sys.argv[1:3])
