"""Paper 2, V10-3 (docs/decisions.md 2026-11-16): the four deviation-3 matching rules switched on in order on the real
write-ins (1 See-references, 2 backslash qualifiers, 3 education and residual qualifiers, 4 sorted tokens). Checks that
no rules reproduces the frozen counts and all rules the corrected counts; per step: unmatched counts and shares by year
and exposure tercile, and the gradient (estimator of record, fepois CR1). Flips (unmatched -> matched) by the first
rule that matches them; a fixed-seed draw of 4 real mappings per rule (default_rng([20261120, rule])). Write-ins are
Census public-use text. Writes matcher_ablation.json and matcher_mappings.csv.

Usage (repository root): PYTHONPATH=src taskset -c 6 python papers/p2_new_work/analysis/postfreeze/matcher_ablation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_estimators as est
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_text as T

HERE = Path(__file__).resolve().parent
AN = HERE.parent


def forms(t: str, r1: bool, r2: bool, r3: bool) -> list[str]:
    t = str(t)
    out = {t}
    s1 = T._SEE.sub("", t) if r1 else t
    bases = [s1] + ([s1.split("\\")[0]] if r2 else [])
    for f in bases:
        out.add(f)
        if r3:
            e = T._EDU.sub("", f)
            out.add(e)
            out.add(T._RESID.sub("", e))
    return sorted(f.strip() for f in out if f.strip())


def keymap(ix: pd.DataFrame, r1, r2, r3, r4) -> dict:
    """key -> first printed entry producing it."""
    km = {}
    for t in ix.title:
        for f in forms(t, r1, r2, r3):
            n = T.normalise_title(f)
            if not n:
                continue
            k = T.match_key(n) if r4 else n
            km.setdefault(k, t)
    return km


STEPS = [(False, False, False, False), (True, False, False, False), (True, True, False, False),
         (True, True, True, False), (True, True, True, True)]
NAMES = ["none (frozen)", "+1 See-references", "+2 backslash qualifiers", "+3 education/residual qualifiers",
         "+4 sorted tokens (corrected)"]


def main() -> None:
    lay = P.h1_layout_real()
    R, _ = P.reference_editions()
    F = yaml.safe_load((AN / "findings.yaml").read_text())["h1"]
    D = yaml.safe_load((AN / "findings_deviation3.yaml").read_text())["h1"]
    wi = {}
    for y in (2019, 2024):
        d = P.writeins(y).assign(code=lambda dd, y=y: A._units(dd.code, y))
        d["norm"] = d.title.map(T.normalise_title)
        d = d[d.title.map(T.valid_title) & (d.norm != "")].reset_index(drop=True)
        d["year"] = y
        wi[y] = d
    E = lay.set_index("occ").E
    terc = pd.qcut(E.dropna(), 3, labels=["T1", "T2", "T3"])
    first = {y: np.full(len(wi[y]), -1) for y in wi}
    entry = {y: [None] * len(wi[y]) for y in wi}
    steps = []
    for s, flags in enumerate(STEPS):
        cnt = {}
        for y in (2019, 2024):
            km = keymap(A._index_on_units(R[y]), *flags)
            keys = wi[y].norm.map(T.match_key) if flags[3] else wi[y].norm
            m = keys.map(km)
            matched = m.notna().to_numpy()
            new = matched & (first[y] < 0)
            first[y][new] = s
            for i in np.flatnonzero(new):
                entry[y][i] = m.iloc[i]
            d = wi[y].assign(k=~matched)
            cnt[y] = d.groupby("code").agg(k=("k", "sum"), n=("k", "size")).reset_index()
        w = A.wide(cnt[2019], cnt[2024], lay)
        long = pd.concat([pd.DataFrame({"occ": w.index, "t": 2019, "k": w.k0, "n": w.n0, "E": w.E}),
                          pd.DataFrame({"occ": w.index, "t": 2024, "k": w.k1, "n": w.n1, "E": w.E})])
        long = long[long.n > 0]
        long = long[long.groupby("occ").k.transform("sum") > 0]
        fe = est.ppml_fepois(long, ["E"], 2024)["E"]
        tt = w.join(terc.rename("terc"))
        steps.append({"step": NAMES[s], "K19": int(w.k0.sum()), "K24": int(w.k1.sum()), "N19": int(w.n0.sum()),
                      "N24": int(w.n1.sum()), "share19": float(w.k0.sum() / w.n0.sum()), "share24": float(w.k1.sum() / w.n1.sum()),
                      "share_by_tercile": {str(t): [float(g.k0.sum() / g.n0.sum()), float(g.k1.sum() / g.n1.sum())] for t, g in tt.groupby("terc", observed=True)},
                      "gradient": {"est": float(fe["est"]), "se": float(fe["se"]), "ci90": [float(x) for x in fe["ci90"]]}})
        print(steps[-1]["step"], steps[-1]["K19"], steps[-1]["K24"], round(fe["est"], 4), flush=True)
    chk = {"frozen_reproduced": steps[0]["K19"] == F["K19"] and steps[0]["K24"] == F["K24"],
           "corrected_reproduced": steps[-1]["K19"] == D["K19"] and steps[-1]["K24"] == D["K24"],
           "frozen_record": [F["K19"], F["K24"]], "corrected_record": [D["K19"], D["K24"]]}
    rows = []
    for y in (2019, 2024):
        d = wi[y].assign(first_rule=first[y], entry=entry[y])
        d["on_units"] = d.code.isin(E.dropna().index)
        d["terc"] = d.code.map(terc).astype(str)
        rows.append(d[d.first_rule >= 1])
    fl = pd.concat(rows, ignore_index=True)
    fl = fl[fl.on_units]
    flips = {NAMES[r]: {"total": int((fl.first_rule == r).sum()),
                        "by_year": fl[fl.first_rule == r].year.value_counts().sort_index().to_dict(),
                        "by_tercile": fl[fl.first_rule == r].terc.value_counts().sort_index().to_dict()} for r in range(1, 5)}
    ex = []
    for r in range(1, 5):
        g = fl[fl.first_rule == r].drop_duplicates("norm").reset_index(drop=True)
        if len(g):
            idx = np.random.default_rng([20261120, r]).choice(len(g), min(4, len(g)), replace=False)
            for i in sorted(idx):
                ex.append({"rule": r, "rule_name": NAMES[r], "year": int(g.year[i]), "write_in": g.title[i], "normalised": g.norm[i],
                           "index_entry_as_printed": g.entry[i], "demonstrable": r <= 3})
    pd.DataFrame(ex).to_csv(HERE / "matcher_mappings.csv", index=False)
    out = {"label": "post-freeze V10-3 (docs/decisions.md 2026-11-16), exploratory; on units with exposure",
           "check": chk, "steps": steps, "flips": flips,
           "demonstrably_wrong_old_nonmatches": int((fl.first_rule <= 3).sum()),
           "plausible_not_demonstrable_rule4": int((fl.first_rule == 4).sum())}
    (HERE / "matcher_ablation.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "steps"}, indent=1, default=str))


if __name__ == "__main__":
    main()
