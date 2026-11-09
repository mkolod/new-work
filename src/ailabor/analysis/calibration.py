"""Paper 2: the level calibration of the rater (preregistration/p2_new_work.md, section 4.4,
"Level calibration"; author decisions 2026-11-09, all ten specification choices confirmed).

A preregistered SENSITIVITY: raw rater labels are primary. For each rater, on the validation set
(existing tasks of the held-out half of O*NET occupations, disjoint from H2's half), across the
validation occupations o of SOC major group g (first two digits of the O*NET-SOC code; one
observation per occupation, unweighted):

    hbar_o = a_g + b_g rbar_o + e_o     (OLS)

hbar_o is the mean human beta score of the occupation's validation tasks (E3 folded into E2),
rbar_o the mean beta score of the rater's modal labels (rule of 2026-11-09) on the same tasks.
A group with fewer than `min_occ` (10) validation occupations, with no validation occupation, or
whose b_g is not positive (or not estimable) uses the map (a, b) fitted the same way on all
validation occupations. Each rater has its own map. A rated item i of group g gets
x~_i = a_g + b_g x_i, NOT clipped to [0, 1].

Uncertainty: the calibrated result's variance given the map (the raw result's own method, applied
to x~) plus the variance of the result over `bootstrap_draws` (2,000) maps re-estimated on
validation occupations resampled with replacement within each SOC major group (seed 20261110),
the Paper 2 data held fixed; intervals use the raw result's critical values (t(G - 1) for the
within-occupation gaps, normal for the clustered means). Reported beside the raw result, outside
the Holm and BH families, never replacing it or its label.

The pure functions here run on any frame (the simulated-data tests in
tests/estimators/test_p2_calibration.py). The only loader of real validation labels,
`validation_occ_means`, refuses before the prereg-p2-v1 tag: the maps are computed only in the
guarded run (p2_run -> p2_analysis.run_all -> calibrated_all).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_secondary as sec

LABEL = ("level-calibrated sensitivity (4.4): rater beta scores mapped to the human scale by SOC "
         "major group; beside the raw result, outside Holm/BH, never replaces it")


# --------------------------------------------------------------------------- groups

def soc_major(occ) -> pd.Series:
    """SOC major group: the first two characters of an O*NET-SOC code (e.g. "15-1252.00" -> "15")."""
    return pd.Series(occ).astype(str).str.strip().str[:2]


def pums_major(members: pd.DataFrame) -> pd.Series:
    """SOC major group of each ACS PUMS code (S3's units), from p2_load.pums_members (pums, soc):
    the most frequent major group among the code's member SOC codes, ties to the lower group
    (one PUMS code, 7640, lists a member under "40-9095", a typo for 49-9095; it maps to 49)."""
    g = members.assign(g=members.soc.astype(str).str[:2])
    return (g.groupby(["pums", "g"]).size().rename("k").reset_index()
            .sort_values(["pums", "k", "g"], ascending=[True, False, True])
            .drop_duplicates("pums").set_index("pums").g)


# --------------------------------------------------------------------------- the map

def occ_means(occ, human, rater) -> pd.DataFrame:
    """One row per validation occupation: hbar (human) and rbar (rater) mean beta scores over
    the occupation's validation tasks that have a usable rater label (the same tasks for both;
    an occupation with none drops out), with its SOC major group and task count."""
    d = pd.DataFrame({"occ": np.asarray(occ, dtype=object), "human": np.asarray(human, dtype=object),
                      "rater": np.asarray(rater, dtype=object)})
    d = d[d.rater.map(sec.usable) & d.human.map(sec.usable)]
    d = d.assign(h=d.human.map(sec.BETA_SCORE).astype(float),
                 r=d.rater.map(sec.BETA_SCORE).astype(float))
    m = d.groupby("occ").agg(h=("h", "mean"), r=("r", "mean"), tasks=("h", "size")).reset_index()
    m["group"] = soc_major(m.occ).to_numpy()
    return m.sort_values("occ").reset_index(drop=True)


def _ols(h: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    rm, hm = r.mean(), h.mean()
    sxx = float(np.sum((r - rm) ** 2))
    if sxx <= 1e-12:
        return float("nan"), float("nan")
    b = float(np.sum((r - rm) * (h - hm)) / sxx)
    return float(hm - b * rm), b


def fit_map(om: pd.DataFrame, min_occ: int = 10) -> dict:
    """The map of section 4.4 from occupation means (columns group, h, r): the pooled OLS on all
    rows and, per group, its own OLS if it has at least `min_occ` rows and a positive, estimable
    slope; otherwise the pooled coefficients (`own` False, with the reason)."""
    h, r = om.h.to_numpy(float), om.r.to_numpy(float)
    a0, b0 = _ols(h, r)
    if not (np.isfinite(b0) and b0 > 0):
        raise ValueError(f"pooled calibration map not usable (b = {b0})")
    out = {"pooled": {"a": a0, "b": b0, "n": int(len(om))}, "groups": {}}
    for g, d in om.groupby("group", sort=True):
        n = len(d)
        if n < min_occ:
            ent = {"a": a0, "b": b0, "n": n, "own": False, "reason": f"fewer than {min_occ}"}
        else:
            a, b = _ols(d.h.to_numpy(float), d.r.to_numpy(float))
            if not np.isfinite(b):
                ent = {"a": a0, "b": b0, "n": n, "own": False, "reason": "slope not estimable",
                       "a_own": a, "b_own": b}
            elif b <= 0:
                ent = {"a": a0, "b": b0, "n": n, "own": False, "reason": "slope <= 0",
                       "a_own": a, "b_own": b}
            else:
                ent = {"a": a, "b": b, "n": n, "own": True, "reason": ""}
        out["groups"][str(g)] = ent
    return out


def coefficients(m: dict, groups) -> tuple[np.ndarray, np.ndarray]:
    """(a_g, b_g) for each element of `groups`; a group absent from the map (no validation
    occupation) gets the pooled map."""
    g = pd.Series(groups).astype(str)
    p = m["pooled"]
    ga = {k: v["a"] for k, v in m["groups"].items()}
    gb = {k: v["b"] for k, v in m["groups"].items()}
    a = g.map(ga).fillna(p["a"]).to_numpy(float)
    b = g.map(gb).fillna(p["b"]).to_numpy(float)
    return a, b


def apply(scores, groups, m: dict) -> np.ndarray:
    """x~ = a_g + b_g x on each item's beta score; not clipped (a missing score stays missing)."""
    a, b = coefficients(m, groups)
    return a + b * np.asarray(scores, float)


def apply_ratings(ratings: pd.DataFrame, group_of_item: pd.Series, m: dict) -> pd.DataFrame:
    """A ratings frame (item, score, ...) with `score` replaced by its calibrated value; the item's
    group comes from `group_of_item` (indexed by item)."""
    g = ratings["item"].map(group_of_item)
    return ratings.assign(score=apply(ratings.score.to_numpy(float), g.to_numpy(), m))


def bootstrap_maps(om: pd.DataFrame, draws: int, seed: int, min_occ: int = 10) -> list[dict]:
    """`draws` maps, each fitted (fit_map, the same fallbacks) on the validation occupations
    resampled with replacement within each SOC major group (group sizes kept)."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(om.group.to_numpy() == g) for g in sorted(om.group.unique())]
    out = []
    for _ in range(draws):
        sel = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx])
        out.append(fit_map(om.iloc[sel], min_occ))
    return out


def report_map(m: dict) -> dict:
    """The map in full (4.4 reporting): pooled (a, b, n) and, per group, a_g, b_g, occupations,
    whether its own fit is used and, if not, why."""
    return {"pooled": dict(m["pooled"]),
            "groups": {g: dict(v) for g, v in sorted(m["groups"].items())},
            "pooled_groups": sorted(g for g, v in m["groups"].items() if not v["own"]),
            "occupations_in_pooled_groups": int(sum(v["n"] for v in m["groups"].values()
                                                    if not v["own"]))}


# --------------------------------------------------------------------------- uncertainty

def combine(given: dict, draws, delta: float | None = None) -> dict:
    """The calibrated result: `given` is the result computed exactly as the raw one on x~ under the
    point map (its se is the variance given the map); `draws` the same estimate under each
    bootstrap map. se = sqrt(se_given^2 + var(draws)); intervals with the raw result's critical
    values (recovered from its own intervals); p from t(G - 1) where the raw result reports a p
    (the within-occupation gaps); the margin position where the raw result has one."""
    key = "est" if "est" in given else "share"
    est = float(given[key])
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    se_g = float(given["se"])
    var_map = float(np.var(d, ddof=1)) if len(d) > 1 else float("nan")
    se = float(np.sqrt(se_g ** 2 + var_map))
    out = {key: est, "se": se, "se_given_map": se_g, "se_map": float(np.sqrt(var_map)),
           "bootstrap_draws": int(len(d))}
    for ci in ("ci90", "ci95"):
        if ci in given:
            lo, hi = given[ci]
            crit = (float(hi) - float(lo)) / (2 * se_g) if se_g > 0 else float("nan")
            out[ci] = (est - crit * se, est + crit * se)
            out[f"crit_{ci[2:]}"] = crit
    if "p" in given and "G" in given:
        out["p"] = float(2 * stats.t.sf(abs(est / se), given["G"] - 1))
    if "margin" in given and "ci90" in out:
        out["margin"] = _margin(out["ci90"], delta)
    for k in ("N", "G", "n", "unrated", "comparators_without_human_label"):
        if k in given:
            out[k] = given[k]
    out["label"] = f"{given.get('label', '')} [calibrated]".strip()
    return out


def _margin(ci, delta):
    from ailabor.analysis import p2_estimators as est
    return est.margin_position(ci, delta)


def calibrated_block(compute, m: dict, boot: list[dict], delta: float | None = None) -> dict:
    """compute(map) -> {name: raw-style result dict} on the calibrated scores; returns
    {name: combine(...)} with the point map and the bootstrap maps (Paper 2 data unchanged)."""
    point = compute(m)
    runs = [compute(mb) for mb in boot]
    out = {}
    for name, r in point.items():
        key = "est" if "est" in r else "share"
        out[name] = combine(r, [x[name][key] if name in x else np.nan for x in runs], delta)
    return out


# --------------------------------------------------------------------------- real loader (guarded)

def validation_occ_means(model: str) -> tuple[pd.DataFrame, dict]:
    """Occupation means of one rater's validation run (data/interim/p2/rater/validation_<model>
    .parquet, finalised with the 2026-11-09 modal rule) against the human labels of
    validation_items.parquet, with the two files' sha256. Refuses before the tag: the maps are
    computed only in the guarded run (4.4, reporting)."""
    from ailabor.analysis import p2_load as P
    from ailabor.analysis import p2_rater as RT
    from ailabor.utils import io
    if not P.has_tag():
        raise PermissionError(f"the calibration maps are computed only after the {P.TAG} tag "
                              "exists (preregistration 4.4)")
    fi = RT.INTERIM / "validation_items.parquet"
    fr = RT.INTERIM / f"validation_{model}.parquet"
    items = pd.read_parquet(fi)
    r = RT.finalize(pd.read_parquet(fr))
    d = items[["item_id", "occ", "human"]].merge(r[["item_id", "label"]], on="item_id",
                                                 how="left")
    files = {str(f.relative_to(io.ROOT)) if f.is_relative_to(io.ROOT) else str(f):
             io.sha256_file(f) for f in (fi, fr)}
    return occ_means(d.occ, d.human, d.label), files
