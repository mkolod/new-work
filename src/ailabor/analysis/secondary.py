"""Paper 2 secondary and descriptive analyses and the rater's bookkeeping
(preregistration/p2_new_work.md, sections 4.4, 4.5, 10).

S1 new-task generation (10.1); shares with occupation-clustered intervals for S2 AI titles, S4 why
a human and the flagged-statement description (4.2, 4.5, 10.2); S7 composition with SDR replicate
weights (10.7); nu, new titles per 1,000 write-ins per year (10.9); H1 heterogeneity by group
(10.8, BH family); and for the rater (4.4): modal label across prompts, beta score, agreement
statistics, the seeded validation half, the blinded author subsample and the determinism check.

The rater itself (pinned open-weight models on the Spark GPU) is not here: the models are not
chosen and the GPU needs the author's confirmation (4.4, Q8). `rate` takes any callable.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_estimators as est

BETA_SCORE = {"E0": 0.0, "E1": 1.0, "E2": 0.5, "E3": 0.5}   # 4.4: E3 folds into E2


# --------------------------------------------------------------------------- S1

def s1_panel(updates: pd.DataFrame) -> dict:
    """Section 10.1, S1: for occupations with updates in both windows, the share of new tasks per
    update on E x post with occupation and update-year effects (pyfixest feols, CRV1 by
    occupation). updates: occ, year, post (0/1), E, share_new (one row per update)."""
    import pyfixest as pf
    both = updates.groupby("occ").post.agg(lambda s: s.nunique() == 2)
    d = updates[updates.occ.isin(both[both].index)].copy()
    d["E_post"] = d.E * d.post
    m = pf.feols("share_new ~ E_post | occ + year", data=d, vcov={"CRV1": "occ"})
    r = m.tidy().loc["E_post"]
    return {"est": float(r["Estimate"]), "se": float(r["Std. Error"]), "p": float(r["Pr(>|t|)"]),
            "ci95": (float(r["2.5%"]), float(r["97.5%"])), "n_occ": int(d.occ.nunique())}


def s1_cross_section(updates: pd.DataFrame) -> dict:
    """Section 10.1, S1: for all updated occupations, the cross-section of the share of new tasks
    on E within each window (HC3, occupation means of the update shares)."""
    import statsmodels.api as sm
    out = {}
    for w, g in updates.groupby("post"):
        m = g.groupby("occ").agg(share_new=("share_new", "mean"), E=("E", "first"))
        f = sm.OLS(m.share_new, sm.add_constant(m.E)).fit(cov_type="HC3")
        out["post" if w else "pre"] = {"est": float(f.params["E"]), "se": float(f.bse["E"]),
                                       "n": len(m)}
    return out


# --------------------------------------------------------------------------- shares

def clustered_share(flag: np.ndarray, cluster: np.ndarray, weights: np.ndarray | None = None
                    ) -> dict:
    """A share with a cluster-robust (linearised ratio, CR1) standard error and 95% interval."""
    f = np.asarray(flag, float)
    w = np.ones_like(f) if weights is None else np.asarray(weights, float)
    s = np.sum(w * f) / np.sum(w)
    codes, ci = np.unique(cluster, return_inverse=True)
    G = len(codes)
    u = np.bincount(ci, w * (f - s), G) / np.sum(w)
    se = np.sqrt(G / (G - 1) * np.sum(u ** 2)) if G > 1 else np.nan
    return {"share": float(s), "se": float(se), "ci95": (s - est.Z975 * se, s + est.Z975 * se),
            "n": len(f), "G": int(G)}


def shares_by(df: pd.DataFrame, flag: str, by: list[str], cluster: str = "occ") -> pd.DataFrame:
    """S2 (10.2), S4 (4.5), flagged-statement counts (4.2): shares of `flag` by groups, each with an
    occupation-clustered interval."""
    rows = []
    for key, g in df.groupby(by):
        r = clustered_share(g[flag].to_numpy(), g[cluster].to_numpy())
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), **r})
    return pd.DataFrame(rows)


def share_difference(df: pd.DataFrame, flag: str, group: str, cluster: str = "occ") -> dict:
    """S4 (4.5) and S2: difference in a share between group = 1 and 0 (LPM, CR1 by occupation)."""
    import pyfixest as pf
    m = pf.feols(f"{flag} ~ {group}", data=df.astype({flag: float, group: float}),
                 vcov={"CRV1": cluster})
    r = m.tidy().loc[group]
    return {"est": float(r["Estimate"]), "se": float(r["Std. Error"]),
            "ci95": (float(r["2.5%"]), float(r["97.5%"]))}


def mean_with_ci(x: np.ndarray, cluster: np.ndarray) -> dict:
    """Mean rated exposure (e.g. of flagged new statements, 4.2) with a clustered interval."""
    return clustered_share(x, cluster)


# --------------------------------------------------------------------------- S7

def sdr_share(flag: np.ndarray, w0: np.ndarray, wr: np.ndarray) -> dict:
    """Section 10.7, S7: a weighted share with the ACS successive-difference replicate variance
    (80 replicates): var = 4/80 sum_r (theta_r - theta_0)^2. wr: (n, 80)."""
    f = np.asarray(flag, float)
    th0 = np.sum(w0 * f) / np.sum(w0)
    thr = (wr * f[:, None]).sum(0) / wr.sum(0)
    R = wr.shape[1]
    se = np.sqrt(4 / R * np.sum((thr - th0) ** 2))
    return {"share": float(th0), "se": float(se), "ci95": (th0 - est.Z975 * se, th0 + est.Z975 * se)}


def sdr_change(f0, w0a, wra, f1, w0b, wrb) -> dict:
    """S7: change in a share from 2019 to 2024 (independent samples: variances add)."""
    a, b = sdr_share(f0, w0a, wra), sdr_share(f1, w0b, wrb)
    d = b["share"] - a["share"]
    se = np.hypot(a["se"], b["se"])
    return {"change": float(d), "se": float(se), "ci95": (d - est.Z975 * se, d + est.Z975 * se)}


# --------------------------------------------------------------------------- nu (10.9)

def nu_rate(k: np.ndarray, n: np.ndarray, years: float, cluster: np.ndarray | None = None) -> dict:
    """Section 10.9: new titles per 1,000 write-ins per year (ratio sum k / sum n x 1000 / years),
    with an occupation-clustered (linearised) interval; years = time from the reference index to
    the sample."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    cluster = np.arange(len(k)) if cluster is None else cluster
    r = clustered_share(k / np.maximum(n, 1e-300), cluster, weights=n)
    f = 1000.0 / years
    return {"nu": r["share"] * f, "se": r["se"] * f, "ci95": (r["ci95"][0] * f, r["ci95"][1] * f)}


# --------------------------------------------------------------------------- heterogeneity (10.8)

def h1_by_group(w: pd.DataFrame, group: str, E: str = "E") -> pd.DataFrame:
    """Section 10.8: beta_1 within each subgroup (wage tercile, majority-degree), equivalent to a
    fully interacted model; BH q-values over the family."""
    rows = []
    for g, d in w.groupby(group):
        r = est.ppml_twosample(d, [E])[E]
        rows.append({"group": g, "est": r["est"], "se": r["se"], "p": r["p"],
                     "ci95": r["ci95"], "ci90": r["ci90"]})
    out = pd.DataFrame(rows)
    out["q"] = est.bh(out.p.to_numpy())
    return out


# --------------------------------------------------------------------------- rater (4.4)

def beta_score(label: str) -> float:
    return BETA_SCORE[label]


def usable(label) -> bool:
    """A usable label: one of E0-E3 (parse_label gives one only when the answer holds exactly one
    distinct label; None, NaN or anything else is not usable)."""
    return isinstance(label, str) and label in BETA_SCORE


def modal_label(labels: list) -> str | None:
    """Section 4.4: modal label across the prompt wordings (author decision 2026-11-09). The mode
    is taken over the wordings that produced a usable label (exactly one distinct E0-E3 label);
    with no mode among them, the first usable wording's label (as the first-wording fallback of
    decision 2026-10-29); None only if no wording gives a usable label. E3 folds into E2. With
    more than three labels a tie between modes goes to the mode that comes first. This replaces
    the rule under which any missing wording made the item missing (2026-11-07)."""
    labs = [("E2" if x == "E3" else x) for x in labels if usable(x)]
    if not labs:
        return None
    vals, cnt = np.unique(labs, return_counts=True)
    if cnt.max() == 1:
        return labs[0]
    top = set(vals[cnt == cnt.max()])
    return next(x for x in labs if x in top)


def cohen_kappa(a: list[str], b: list[str]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def validation_stats(rater: pd.Series, human: pd.Series, occ: pd.Series) -> dict:
    """Section 4.4: agreement with Eloundou et al.'s human labels on the held-out occupations:
    Cohen's kappa and raw agreement on three categories and on E1 vs not, and the occupation-level
    Spearman correlation of the beta score."""
    r = rater.replace("E3", "E2").to_numpy()
    h = human.replace("E3", "E2").to_numpy()
    r1, h1 = np.where(r == "E1", "E1", "no"), np.where(h == "E1", "E1", "no")
    d = pd.DataFrame({"occ": occ.to_numpy(), "r": [BETA_SCORE[x] for x in r],
                      "h": [BETA_SCORE[x] for x in h]}).groupby("occ").mean()
    rho = stats.spearmanr(d.r, d.h).statistic if len(d) > 2 else float("nan")
    return {"kappa3": cohen_kappa(r, h), "agree3": float(np.mean(r == h)),
            "kappa_e1": cohen_kappa(r1, h1), "agree_e1": float(np.mean(r1 == h1)),
            "spearman_occ": float(rho), "n_tasks": len(r), "n_occ": len(d)}


def validation_half(occupations: list[str], seed: int) -> tuple[list[str], list[str]]:
    """Section 4.4: a seeded random half of O*NET occupations for validation (excluded from H2) and
    the other half (H2 eligible)."""
    occ = sorted(occupations)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(occ))
    h = len(occ) // 2
    val = sorted(occ[i] for i in idx[:h])
    return val, sorted(occ[i] for i in idx[h:])


def author_subsample(new_ids: list, existing_ids: list, seed: int, n_each: int = 75) -> list:
    """Section 4.4: 150 items (75 new, 75 existing), seeded, shuffled together (blind)."""
    rng = np.random.default_rng(seed)
    a = list(rng.choice(sorted(new_ids), n_each, replace=False))
    b = list(rng.choice(sorted(existing_ids), n_each, replace=False))
    items = a + b
    return [items[i] for i in rng.permutation(len(items))]


def rate(items: pd.DataFrame, rater, prompts: list[str], seed: int) -> pd.DataFrame:
    """Section 4.4: rate shuffled items (occupation title and task text only, never whether new)
    with `rater(prompt, occupation_title, text, seed) -> label` for each prompt; returns per-prompt
    labels, the modal label and its beta score."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    rows = []
    for i in order:
        r = items.iloc[i]
        labs = [rater(p, r.occ_title, r.text, seed) for p in prompts]
        rows.append({"item_id": r.item_id, **{f"label_{j}": x for j, x in enumerate(labs)},
                     "label": modal_label(labs)})
    out = pd.DataFrame(rows)
    out["score"] = out.label.map(BETA_SCORE)
    return out.sort_values("item_id").reset_index(drop=True)


def ratings_digest(r: pd.DataFrame) -> str:
    """Section 13 check 7: digest of a rating run (labels by item), compared across reruns."""
    payload = json.dumps(r.sort_values("item_id")[["item_id", "label"]].astype(str).values.tolist())
    return hashlib.sha256(payload.encode()).hexdigest()
