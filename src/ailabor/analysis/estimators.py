"""Paper 2 estimators (preregistration/p2_new_work.md, sections 6-8, 10-12).

H1/H3 (6.1, 6.3): Poisson PML on occupation x sample counts with occupation and sample effects and
log n as offset, CR1 by occupation. The estimator of record is pyfixest `fepois` (`ppml_fepois`).
With two samples, occupation-effect PPML is exactly a binomial logit of the later sample's count on
the occupation's total (Poisson-multinomial equivalence): logit p_o = log(n_o,24 / n_o,19) + tau +
x_o' beta. `binom_fit` uses this for speed (Monte Carlo, randomisation inference, allocation
draws); its estimate and CR1 standard error equal fepois to 1e-6
(tests/estimators/test_p2_ppml_gradient.py, tests/crosscheck/test_p2_fixest.py).

H1 p-value of record (7): studentised permutation of exposure across occupations (author
decision 2026-11-05). H3 (6.3): randomisation over
placebo sets of three occupations, inversion by a grid or exactly. H1 pre-trend, relative-magnitude
widening and the wording gate (8), with the 2009 crosswalk allocation draws.

H2 (6.2): within-occupation OLS gap with CR3 by occupation (pyfixest CRV3 is the reference;
`within_gap` computes the same closed form fast) and CR1 beside it.

H4 (6.4): weighted long difference with the software group as one aggregated unit, randomisation
over placebo triples of donors, exact inversion.

S5 (10.5, 8): trend-stationary and random-walk-with-drift extrapolations with the ADF/KPSS pretest,
HAC (Newey-West, S = 1.3 sqrt T) with fixed-b critical values simulated for the design, and the
ES rule 3a(4) "does the pretest matter" classification.

Reporting (2, 7, 11, 12, 15): positions relative to 0 and +-Delta, labels, Holm and BH, MDE, Bonferroni
look levels, and the section 11 translations.
"""
from __future__ import annotations

from functools import lru_cache
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import special, stats

Z975 = stats.norm.ppf(0.975)
Z95 = stats.norm.ppf(0.95)
Z80 = stats.norm.ppf(0.80)


# =========================================================================== exposure

def standardise(e: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Section 5: mean 0, sd 1 across occupations, weighted by employment (OEWS May 2021)."""
    e = np.asarray(e, float)
    w = np.ones_like(e) if w is None else np.asarray(w, float)
    m = np.average(e, weights=w)
    sd = np.sqrt(np.average((e - m) ** 2, weights=w))
    return (e - m) / sd


# =========================================================================== H1 / H3 PPML

def wide_counts(df: pd.DataFrame, t0: int, t1: int) -> pd.DataFrame:
    """Occupation x sample long data (occ, t, k, n, ...) to one row per occupation with k0, n0, k1,
    n1 for samples t0 and t1; occupations missing from either sample are dropped."""
    a = df[df.t == t0].set_index("occ")
    b = df[df.t == t1].set_index("occ")
    occ = a.index.intersection(b.index)
    out = pd.DataFrame({"k0": a.loc[occ, "k"], "n0": a.loc[occ, "n"],
                        "k1": b.loc[occ, "k"], "n1": b.loc[occ, "n"]}, index=occ)
    return out


def _binom_ll(K: np.ndarray, k1: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Binomial-logit log likelihood (up to a constant), summed over the last axis."""
    return np.sum(k1 * eta - K * np.logaddexp(0.0, eta), axis=-1)


def _halve(ll, b: np.ndarray, step: np.ndarray, max_halvings: int = 50) -> np.ndarray:
    """Step-halving safeguard for Newton on the concave binomial-logit likelihood (bug fix
    2026-10-31, docs/decisions.md): a full Newton step is kept whenever it does not lower the
    log likelihood (beyond rounding), so every fit that converged before follows the same
    iterates; only steps that would lower it (undamped Newton overshooting and diverging, as for
    a one-occupation placebo set with an extreme offset) are halved until it does not.
    b, step: (B, p); ll maps (B, p) coefficients to (B,) log likelihoods."""
    l0 = ll(b)
    tol = 1e-9 * (1.0 + np.abs(l0))
    step = step.copy()
    for _ in range(max_halvings):
        l1 = ll(b + step)
        bad = ~(l1 >= l0 - tol)
        if not bad.any():
            break
        step[bad] *= 0.5
    return step


def binom_fit(K: np.ndarray, k1: np.ndarray, off: np.ndarray, X: np.ndarray,
              tol: float = 1e-12, maxit: int = 100) -> dict:
    """Conditional (binomial-logit) form of two-sample occupation-effect PPML. K = k0 + k1 > 0,
    off = log(n1 / n0), X = regressors that change between samples (no intercept: the sample
    effect tau is added as the first column). Returns coef (tau, beta...), CR1-by-occupation vcov
    with pyfixest's small-sample factor for fepois (G/(G-1) x (N-1)/(N-k), N = 2G Poisson rows,
    k = number of coefficients + 2, as pyfixest counts it), and the fitted p."""
    Z = np.column_stack([np.ones(len(K)), X])
    b = np.zeros(Z.shape[1])
    b[0] = np.log(max(k1.sum(), 0.5) / max((K - k1).sum(), 0.5)) - np.average(off, weights=K)
    for _ in range(maxit):
        p = special.expit(off + Z @ b)
        g = Z.T @ (k1 - K * p)
        H = (Z * (K * p * (1 - p))[:, None]).T @ Z
        step = np.linalg.solve(H, g)
        step = _halve(lambda bb: _binom_ll(K, k1, off + bb @ Z.T), b[None], step[None])[0]
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    p = special.expit(off + Z @ b)
    H = (Z * (K * p * (1 - p))[:, None]).T @ Z
    s = Z * (k1 - K * p)[:, None]
    Hi = np.linalg.inv(H)
    G = len(K)
    N = 2 * G
    kk = Z.shape[1] - 1 + 2       # pyfixest counts the two sample-effect levels (checked)
    adj = G / (G - 1) * (N - 1) / (N - kk)
    V = adj * Hi @ (s.T @ s) @ Hi
    return {"coef": b, "vcov": V, "p": p, "G": G}


def binom_fit_batch(K: np.ndarray, k1: np.ndarray, off: np.ndarray, X: np.ndarray,
                    tol: float = 1e-10, maxit: int = 60) -> np.ndarray:
    """Point estimates of binom_fit for a batch of designs. X: (B, G, p) or (G, p) with K, k1, off
    of shape (B, G) or (G,). Returns (B, p + 1) coefficients (tau first)."""
    X = np.asarray(X, float)
    if X.ndim == 2:
        X = X[None]
    B, G, p = X.shape
    K = np.broadcast_to(K, (B, G)).astype(float)
    k1 = np.broadcast_to(k1, (B, G)).astype(float)
    off = np.broadcast_to(off, (B, G)).astype(float)
    Z = np.concatenate([np.ones((B, G, 1)), X], axis=2)
    b = np.zeros((B, p + 1))
    b[:, 0] = (np.log(np.maximum(k1.sum(1), 0.5) / np.maximum((K - k1).sum(1), 0.5))
               - (off * K).sum(1) / K.sum(1))
    for _ in range(maxit):
        eta = off + np.einsum("bgp,bp->bg", Z, b)
        pr = special.expit(eta)
        g = np.einsum("bgp,bg->bp", Z, k1 - K * pr)
        w = K * pr * (1 - pr)
        H = np.einsum("bgp,bg,bgq->bpq", Z, w, Z)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        step = _halve(lambda bb: _binom_ll(K, k1, off + np.einsum("bgp,bp->bg", Z, bb)), b, step)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    return b


def separated(x: np.ndarray, K: np.ndarray, k1: np.ndarray) -> bool:
    """A 0/1 group dummy separates in the binomial form when its cells have no new title in the
    later sample or all of them there (the PPML coefficient is then infinite)."""
    m = np.asarray(x) != 0
    if not np.all(np.isin(np.asarray(x), (0.0, 1.0))):
        return False
    s1, sK = k1[m].sum(), K[m].sum()
    return bool(s1 == 0 or s1 == sK)


def ppml_twosample(w: pd.DataFrame, terms: list[str], level: float = 0.95) -> dict:
    """H1 (6.1) / H3 (6.3) / pre-trend (8) via binom_fit on wide data (k0, n0, k1, n1 and the
    regressors, each multiplied by the later-sample indicator). Occupations with no new title in
    either sample, or no write-in in one sample, drop out (reported as n_zero). Normal critical
    values and p-values, as pyfixest fepois reports them."""
    K = (w.k0 + w.k1).to_numpy(float)
    keep = (K > 0) & (w.n0.to_numpy() > 0) & (w.n1.to_numpy() > 0)
    d = w[keep]
    off = np.log(d.n1.to_numpy(float) / d.n0.to_numpy(float))
    X = d[terms].to_numpy(float)
    k1v, Kv = d.k1.to_numpy(float), K[keep]
    # a group whose cells all dropped, or a group dummy that separates (no new title in one
    # sample), has no finite estimate; reported as NaN with the flag
    ok = np.array([np.any(X[:, j] != 0) and not separated(X[:, j], Kv, k1v)
                   for j in range(X.shape[1])])
    f = binom_fit(K[keep], d.k1.to_numpy(float), off, X[:, ok])
    se = np.full(len(terms), np.nan)
    b = np.full(len(terms), np.nan)
    se[ok] = np.sqrt(np.diag(f["vcov"]))[1:]
    b[ok] = f["coef"][1:]
    G = f["G"]
    tq = {lv: stats.norm.ppf(0.5 + lv / 2) for lv in (0.90, 0.95)}   # as pyfixest fepois
    out = {"G": int(G), "n_zero": int((~keep).sum()),
           "separated": [t for t, o in zip(terms, ok) if not o]}
    for j, t in enumerate(terms):
        tt = b[j] / se[j]
        out[t] = {"est": float(b[j]), "se": float(se[j]),
                  "ci90": (b[j] - tq[0.90] * se[j], b[j] + tq[0.90] * se[j]),
                  "ci95": (b[j] - tq[0.95] * se[j], b[j] + tq[0.95] * se[j]),
                  "p": float(2 * stats.norm.sf(abs(tt)))}
    return out


def ppml_fepois(df: pd.DataFrame, terms: list[str], post: int, weights: str | None = None) -> dict:
    """Estimator of record for H1 and H3 (6.1, 6.3): pyfixest fepois of k on terms x 1[t = post]
    with occupation and sample effects, offset log n, CR1 by occupation. df long: occ, t, k, n and
    the terms (time-invariant; multiplied by the post indicator here)."""
    import pyfixest as pf
    d = df.copy()
    rhs = []
    for t in terms:
        d[f"{t}_post"] = d[t] * (d.t == post)
        rhs.append(f"{t}_post")
    d["log_n"] = np.log(d.n)
    kw = {"weights": weights} if weights else {}
    m = pf.fepois(f"k ~ {' + '.join(rhs)} | occ + t", data=d, offset="log_n",
                  vcov={"CRV1": "occ"}, **kw)
    tidy = m.tidy()
    ci90 = m.confint(alpha=0.10)
    out = {"nobs": int(m._N)}
    for t in terms:
        r = tidy.loc[f"{t}_post"]
        out[t] = {"est": float(r["Estimate"]), "se": float(r["Std. Error"]),
                  "p": float(r["Pr(>|t|)"]),
                  "ci95": (float(r["2.5%"]), float(r["97.5%"])),
                  "ci90": tuple(float(x) for x in ci90.loc[f"{t}_post"])}
    return out


def level_by_tercile(w: pd.DataFrame, E: str = "E") -> dict:
    """6.1: level effects by exposure tercile: the change in the log new-title rate in each tercile
    relative to the bottom one (terciles of E across occupations in the regression)."""
    q = np.quantile(w[E], [1 / 3, 2 / 3])
    d = w.assign(T2=(w[E] > q[0]) & (w[E] <= q[1]), T3=w[E] > q[1]).astype({"T2": float,
                                                                         "T3": float})
    r = ppml_twosample(d, ["T2", "T3"])
    return {"T2": r["T2"], "T3": r["T3"], "cuts": q.tolist()}


def binom_cr1_se_batch(K: np.ndarray, k1: np.ndarray, off: np.ndarray, X: np.ndarray,
                      coef: np.ndarray, col: int = 0) -> np.ndarray:
    """CR1-by-occupation se of regressor `col` (0-based, tau excluded) for a batch of binomial
    fits from `binom_fit_batch`, with binom_fit's small-sample factor; equal to binom_fit's se
    (tests/estimators/test_p2_studperm.py). X: (B, G, p) or (G, p); coef: (B, p + 1)."""
    X = np.asarray(X, float)
    if X.ndim == 2:
        X = X[None]
    B, G, p = X.shape
    Z = np.concatenate([np.ones((B, G, 1)), X], axis=2)
    pr = special.expit(off + np.einsum("bgp,bp->bg", Z, coef))
    w = K * pr * (1 - pr)
    H = np.einsum("bgp,bg,bgq->bpq", Z, w, Z)
    s = Z * (k1 - K * pr)[..., None]
    M = np.einsum("bgp,bgq->bpq", s, s)
    Hi = np.linalg.inv(H)
    V = Hi @ M @ Hi
    N, kk = 2 * G, p + 2
    adj = G / (G - 1) * (N - 1) / (N - kk)
    return np.sqrt(adj * V[:, col + 1, col + 1])


def permutation_p(w: pd.DataFrame, E: str, rng: np.random.Generator, reps: int = 999,
                  extra: list[str] | None = None) -> dict:
    """Section 7, H1's p-value of record: the STUDENTISED permutation test (author decision
    2026-11-05, replacing the raw-coefficient permutation of D-2.8, which over-rejected on the
    real layout because the information-weighted variance of E differs from its unweighted
    variance; dryrun/PERMUTATION_DIAGNOSIS.md). E is permuted across occupations (reps draws, the
    same draws as before); each fit is studentised by its own CR1 se, t = b / se_CR1, and
    p = (1 + #{|t*| >= |t|}) / (1 + reps). The raw-coefficient p of the same draws is returned
    beside it as `p_unstudentised` (shown, not of record)."""
    extra = extra or []
    K = (w.k0 + w.k1).to_numpy(float)
    keep = (K > 0) & (w.n0.to_numpy() > 0) & (w.n1.to_numpy() > 0)
    d = w[keep]
    Kk, k1 = K[keep], d.k1.to_numpy(float)
    off = np.log(d.n1.to_numpy(float) / d.n0.to_numpy(float))
    Xbase = d[[E, *extra]].to_numpy(float)
    c0 = binom_fit_batch(Kk, k1, off, Xbase)
    b0 = c0[0, 1]
    t0 = b0 / binom_cr1_se_batch(Kk, k1, off, Xbase, c0)[0]
    e_all = w[E].to_numpy(float)
    perms = np.stack([rng.permutation(e_all)[keep] for _ in range(reps)])
    Xb = np.repeat(Xbase[None], reps, axis=0)
    Xb[:, :, 0] = perms
    cb = binom_fit_batch(Kk, k1, off, Xb)
    bs = cb[:, 1]
    ts = bs / binom_cr1_se_batch(Kk, k1, off, Xb, cb)
    return {"est": float(b0), "t": float(t0),
            "p": float((1 + np.sum(np.abs(ts) >= abs(t0))) / (1 + reps)),
            "p_unstudentised": float((1 + np.sum(np.abs(bs) >= abs(b0))) / (1 + reps)),
            "statistic": "studentised (CR1) permutation", "reps": int(reps)}


# --------------------------------------------------------------------------- H3 randomisation

def placebo_sets(donors: pd.DataFrame, group_col: str, target_group, size: int, n_random: int,
                 rng: np.random.Generator) -> list[tuple]:
    """Section 6.3 [Q6]: every set of `size` donors in the target's SOC major group, plus n_random
    random sets from all donors (sorted tuples; duplicates of the first kind allowed, as drawn)."""
    same = sorted(donors.loc[donors[group_col] == target_group, "occ"])
    sets = [tuple(c) for c in combinations(same, size)]
    allo = donors.occ.to_numpy()
    for _ in range(n_random):
        sets.append(tuple(sorted(rng.choice(allo, size=size, replace=False))))
    return sets


def _matched_random_sets(ids: np.ndarray, weight: np.ndarray, lo: float, hi: float, n: int,
                         rng: np.random.Generator, size: int = 3, max_draws: int = 2_000_000,
                         batch: int = 20_000) -> tuple[list[tuple], int]:
    """n random sets of `size` distinct ids whose summed weight lies in [lo, hi], uniform over the
    qualifying sets (rejection sampling: uniform index tuples, rows with a repeated id dropped,
    then the window). At most max_draws candidates; returns (sets, candidates drawn)."""
    ids = np.asarray(ids)
    weight = np.asarray(weight, float)
    out: list[tuple] = []
    drawn = 0
    if len(ids) < size:
        return out, drawn
    while len(out) < n and drawn < max_draws:
        m = min(batch, max_draws - drawn)
        idx = rng.integers(0, len(ids), size=(m, size))
        drawn += m
        srt = np.sort(idx, axis=1)
        distinct = np.all(np.diff(srt, axis=1) > 0, axis=1)
        tot = weight[idx].sum(1)
        ok = distinct & (tot >= lo) & (tot <= hi)
        for row in idx[ok][: n - len(out)]:
            out.append(tuple(sorted(ids[row])))
    return out, drawn


def placebo_sets_matched(donors: pd.DataFrame, group_col: str, target_group, size: int,
                         n_random: int, rng: np.random.Generator, weight_col: str,
                         target: float, ratio: float = 2.0, max_draws: int = 2_000_000
                         ) -> tuple[list[tuple], dict]:
    """H3 placebo sets restricted to sets of comparable count (author decision 2026-11-01, 1a;
    DESIGN.md section 10.3): as `placebo_sets`, but a set qualifies only if the sum of its
    members' `weight_col` (the 2019 new-title count) lies in [target / ratio, target x ratio],
    target = the software group's own sum. Every qualifying same-major-group set, plus n_random
    random qualifying sets of all donors (uniform over qualifying sets). Returns (sets, info)."""
    lo, hi = target / ratio, target * ratio
    wmap = donors.set_index("occ")[weight_col]
    same = sorted(donors.loc[donors[group_col] == target_group, "occ"])
    sets = [tuple(c) for c in combinations(same, size) if lo <= wmap[list(c)].sum() <= hi]
    n_same = len(sets)
    rnd, drawn = _matched_random_sets(donors.occ.to_numpy(), donors[weight_col].to_numpy(float),
                                      lo, hi, n_random, rng, size, max_draws)
    sets += rnd
    return sets, {"n_same": n_same, "n_random": len(rnd), "candidates": drawn,
                  "window": (lo, hi)}


def group_ri(w: pd.DataFrame, group: str, sets: list[tuple], controls: list[str],
             fixed_groups: list[str] | None = None) -> dict:
    """Section 6.3: beta_3 for the real group and for each placebo set. The real group's and the
    fixed groups' occupations (fixed_groups: data and research scientists, with their own beta)
    are left out of the placebo fits, which is the same as giving each of them its own term
    (decision 2026-10-29: the text does not say how the real group enters placebo fits). Then
    imposing beta_3 = b on the real group moves only its own estimate, by exactly -b, and the
    placebo distribution is fixed, so the interval inverts exactly (ri_interval_exact). Placebo
    sets whose members all lack new titles, or that separate (no new title in one sample), have no
    finite estimate and are left out (counted as n_separated). Returns the estimate, the placebo
    estimates and the p-value (share of placebo |b| >= |b|, as section 6.3 states, and the
    (1 + #)/(1 + N) version beside it)."""
    fixed_groups = fixed_groups or []
    K = (w.k0 + w.k1).to_numpy(float)
    keep = (K > 0) & (w.n0.to_numpy() > 0) & (w.n1.to_numpy() > 0)
    d = w[keep]
    Kk = K[keep]
    off = np.log(d.n1.to_numpy(float) / d.n0.to_numpy(float))
    k1 = d.k1.to_numpy(float)
    fixed = [c for c in fixed_groups if np.any(d[c].to_numpy() != 0)
             and not separated(d[c].to_numpy(float), Kk, k1)]
    nan = {"est": float("nan"), "placebo": np.array([]), "p": float("nan"),
           "p_plus1": float("nan"), "n_placebo": 0, "n_separated": 0}
    if not np.any(d[group].to_numpy() != 0) or separated(d[group].to_numpy(float), Kk, k1):
        return nan
    real = binom_fit_batch(Kk, k1, off, d[[group, *controls, *fixed]].to_numpy(float))[0, 1]
    # placebo fits: drop the real and fixed groups' occupations
    out_m = np.zeros(len(d), bool)
    for c in [group, *fixed_groups]:
        out_m |= d[c].to_numpy() != 0
    dp = d[~out_m]
    Kp, k1p, offp = Kk[~out_m], k1[~out_m], off[~out_m]
    pos = {o: i for i, o in enumerate(dp.index)}
    Xc = dp[controls].to_numpy(float)
    B = len(sets)
    Xb = np.zeros((B, len(dp), Xc.shape[1] + 1))
    Xb[:, :, 1:] = Xc
    valid = np.ones(B, bool)
    sep = np.zeros(B, bool)
    for i, st in enumerate(sets):
        idx = [pos[o] for o in st if o in pos]
        if len(idx) == 0:            # every member had no new title in either sample
            valid[i] = False
            continue
        Xb[i, idx, 0] = 1.0
        s1, sK = k1p[idx].sum(), Kp[idx].sum()
        sep[i] = s1 == 0 or s1 == sK
    fit = valid & ~sep
    bs = binom_fit_batch(Kp, k1p, offp, Xb[fit])[:, 1] if fit.any() else np.array([])
    # a separated placebo set has no finite estimate; it is left out of the reference
    # distribution and counted (decision 2026-10-29, for the author: the text does not say)
    return {"est": float(real), "placebo": bs, "n_separated": int((valid & sep).sum()),
            **ri_p(real, bs)}


def ri_p(est: float, placebo: np.ndarray, null: float = 0.0) -> dict:
    a = np.abs(placebo)
    c = np.sum(a >= abs(est - null))
    return {"p": float(c / len(a)), "p_plus1": float((1 + c) / (1 + len(a))), "n_placebo": len(a)}


def ri_interval_exact(est: float, placebo: np.ndarray, alpha: float) -> tuple[float, float]:
    """Exact inversion of the placebo test: {b: share(|placebo| >= |est - b|) > alpha}. Imposing
    beta = b on the real group shifts its estimate to est - b exactly and leaves the placebo
    estimates unchanged (the real group is not in the placebo fits)."""
    a = np.sort(np.abs(placebo))[::-1]
    j = int(np.floor(alpha * len(a)))
    if j >= len(a):
        return (est, est)
    c = a[j]
    return (est - c, est + c)


def ri_interval_grid(est: float, placebo: np.ndarray, alpha: float, grid: np.ndarray) -> tuple:
    """Section 6.3: inversion over a grid of b (the accepted grid points' range)."""
    acc = [b for b in grid if ri_p(est, placebo, b)["p"] > alpha]
    return (min(acc), max(acc)) if acc else (np.nan, np.nan)


# --------------------------------------------------------------------------- H1 pre-trend (8)

class Allocator:
    """Section 3.2: map 2009 counts on 2002 codes to 2018 codes with the crosswalk (code02, occ,
    share; shares sum to 1 per code02, from 2019 employment). `expected` multiplies counts by
    shares (not integers); `draw` allocates each write-in of a split code by a multinomial draw
    and its new-title status within it (multivariate hypergeometric), one-to-one codes directly.
    occ_order fixes the output order (occupations absent from the crosswalk get 0)."""

    def __init__(self, xwalk: pd.DataFrame, occ_order):
        x = xwalk.sort_values(["code02", "occ"]).reset_index(drop=True)
        self.occ_order = list(occ_order)
        pos = {o: i for i, o in enumerate(self.occ_order)}
        self.codes = sorted(x.code02.unique())
        cpos = {c: i for i, c in enumerate(self.codes)}
        self.x_code = x.code02.map(cpos).to_numpy()
        self.x_occ = x.occ.map(pos).to_numpy()
        self.x_share = x.share.to_numpy(float)
        sizes = np.bincount(self.x_code, minlength=len(self.codes))
        self.single = sizes[self.x_code] == 1
        self.splits = [np.flatnonzero(self.x_code == c) for c in np.flatnonzero(sizes > 1)]

    def _vec(self, counts02: pd.DataFrame, col: str) -> np.ndarray:
        v = counts02.set_index("code02")[col].reindex(self.codes).fillna(0).to_numpy()
        return v

    def expected(self, counts02: pd.DataFrame) -> pd.DataFrame:
        k, n = self._vec(counts02, "k"), self._vec(counts02, "n")
        kk = np.bincount(self.x_occ, k[self.x_code] * self.x_share, len(self.occ_order))
        nn = np.bincount(self.x_occ, n[self.x_code] * self.x_share, len(self.occ_order))
        return pd.DataFrame({"occ": self.occ_order, "k": kk, "n": nn})

    def draw(self, counts02: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        k = self._vec(counts02, "k").astype(np.int64)
        n = self._vec(counts02, "n").astype(np.int64)
        kx = np.where(self.single, k[self.x_code], 0)
        nx = np.where(self.single, n[self.x_code], 0)
        for rows in self.splits:
            c = self.x_code[rows[0]]
            sh = self.x_share[rows]
            nn = rng.multinomial(n[c], sh / sh.sum())
            kx[rows] = rng.multivariate_hypergeometric(nn, k[c]) if k[c] > 0 else 0
            nx[rows] = nn
        L = len(self.occ_order)
        return pd.DataFrame({"occ": self.occ_order, "k": np.bincount(self.x_occ, kx, L),
                             "n": np.bincount(self.x_occ, nx, L)})


def allocate_2009(counts02: pd.DataFrame, xwalk: pd.DataFrame, rng: np.random.Generator | None
                  ) -> pd.DataFrame:
    """Section 3.2 (see Allocator): one allocation of 2009 counts to 2018 codes; rng None gives
    the expected allocation."""
    al = Allocator(xwalk, sorted(xwalk.occ.unique()))
    return al.expected(counts02) if rng is None else al.draw(counts02, rng)


def pretrend(w_pre_draws: list[pd.DataFrame], E: str = "E", years: float = 10.0,
             scale_to: float = 5.0) -> dict:
    """Section 8: beta_1^pre from the 2009 -> 2019 PPML for each allocation draw, combined by Rubin's
    rules (mean; variance = mean within + (1 + 1/D) between), then scaled to a five-year interval.
    Raw p from the normal (the combination has no exact t)."""
    fits = [ppml_twosample(w, [E])[E] for w in w_pre_draws]
    b = np.array([f["est"] for f in fits])
    v = np.array([f["se"] ** 2 for f in fits])
    D = len(b)
    var = v.mean() + ((1 + 1 / D) * b.var(ddof=1) if D > 1 else 0.0)
    s = scale_to / years
    est, se = b.mean() * s, np.sqrt(var) * s
    return {"est": float(est), "se": float(se), "p": float(2 * stats.norm.sf(abs(est / se))),
            "between_sd": float(b.std(ddof=1) * s) if D > 1 else 0.0, "draws": D}


def rr_widen(ci: tuple, b_pre: float, mbar: float) -> tuple:
    """Section 8: relative-magnitude widening of the H1 interval by Mbar |beta_pre|."""
    return (ci[0] - mbar * abs(b_pre), ci[1] + mbar * abs(b_pre))


def wording_gate(pre: dict, ci_h1: tuple, alpha: float = 0.05) -> str:
    """Section 8 gate: "descriptive" if beta_pre has raw p < 0.05 and the Mbar = 1 interval includes
    zero; "causal" otherwise. Numbers are the same in both branches; only the wording changes."""
    lo, hi = rr_widen(ci_h1, pre["est"], 1.0)
    return "descriptive" if (pre["p"] < alpha and lo <= 0 <= hi) else "causal"


def additions_on_exposure(add: pd.DataFrame, E: str = "E", base: str = "n_old") -> dict:
    """Section 4.1 (e), robustness 14: titles added between the December 2019 and 2022 index
    editions, by occupation, related to exposure in a cross-section: Poisson PML of the count on
    E with log of the occupation's December 2019 index titles as offset, HC1 (robust) se
    (decision 2026-10-29: the text names the relation, not the model). Flagged in every report
    because the 2022 index may contain 2024-sample responses."""
    import statsmodels.api as sm
    d = add[add[base] > 0]
    m = sm.GLM(d["added"], sm.add_constant(d[[E]]), family=sm.families.Poisson(),
               offset=np.log(d[base])).fit(cov_type="HC1")
    ci = m.conf_int(0.05).loc[E]
    return {"est": float(m.params[E]), "se": float(m.bse[E]), "p": float(m.pvalues[E]),
            "ci95": (float(ci[0]), float(ci[1])), "n": len(d)}


# =========================================================================== H2 (6.2)

def within_gap(y: np.ndarray, new: np.ndarray, occ: np.ndarray) -> dict:
    """Section 6.2: theta from y = gamma_occ + theta New + u (OLS), CR3 by occupation in pyfixest's
    CRV3 form (leave-one-cluster-out estimates centred at the full estimate, scaled by
    G/(G - 1) x (N - 1)/(N - 2), as pyfixest does), t(G - 1) inference, and CR1 and the textbook
    jackknife ((G - 1)/G) beside it. Occupations without variation in New contribute
    nothing and are dropped first (as the fixed effect absorbs them)."""
    y = np.asarray(y, float)
    x = np.asarray(new, float)
    codes, occ_i = np.unique(occ, return_inverse=True)
    G0 = len(codes)
    cnt = np.bincount(occ_i, minlength=G0)
    xm = np.bincount(occ_i, x, G0) / cnt
    ym = np.bincount(occ_i, y, G0) / cnt
    xt, yt = x - xm[occ_i], y - ym[occ_i]
    sxx_g = np.bincount(occ_i, xt * xt, G0)
    sxy_g = np.bincount(occ_i, xt * yt, G0)
    use = sxx_g > 1e-12
    sxx, sxy = sxx_g[use].sum(), sxy_g[use].sum()
    th = sxy / sxx
    G = int(use.sum())
    N = int(np.isin(occ_i, np.flatnonzero(use)).sum())
    loo = (sxy - sxy_g[use]) / (sxx - sxx_g[use])
    ss = np.sum((loo - th) ** 2)
    v3 = G / (G - 1) * (N - 1) / (N - 2) * ss       # pyfixest CRV3 scaling (checked in tests)
    v3_jk = (G - 1) / G * ss                         # textbook jackknife scaling, shown beside
    e = yt - th * xt
    sg = np.bincount(occ_i, xt * e, G0)[use]
    # pyfixest's CRV1 factor with occupation effects nested in the clusters (checked in tests)
    v1 = G / (G - 1) * (N - 1) / (N - 2) * np.sum(sg ** 2) / sxx ** 2
    se3 = np.sqrt(v3)
    tq90, tq95 = stats.t.ppf(0.95, G - 1), stats.t.ppf(0.975, G - 1)
    return {"est": float(th), "se": float(se3), "se_cr1": float(np.sqrt(v1)),
            "se_jk": float(np.sqrt(v3_jk)), "G": G, "N": N,
            "ci90": (th - tq90 * se3, th + tq90 * se3), "ci95": (th - tq95 * se3, th + tq95 * se3),
            "p": float(2 * stats.t.sf(abs(th / se3), G - 1))}


def within_gap_pyfixest(df: pd.DataFrame, y: str = "x", new: str = "is_new",
                        occ: str = "occ") -> dict:
    """Section 6.2, estimator of record: pyfixest feols(y ~ New | occ), vcov CRV3 by occupation."""
    import pyfixest as pf
    m = pf.feols(f"{y} ~ {new} | {occ}", data=df, vcov={"CRV3": occ})
    r = m.tidy().loc[new]
    return {"est": float(r["Estimate"]), "se": float(r["Std. Error"]), "p": float(r["Pr(>|t|)"]),
            "ci95": (float(r["2.5%"]), float(r["97.5%"]))}


# =========================================================================== H4 (6.4)

def aggregate_units(df: pd.DataFrame, members: list, unit: str) -> pd.Series:
    """Section 6.4: an aggregated unit (the software group or a placebo triple). Employment sums
    over members in each year; the mean wage is the employment-weighted mean of members' mean
    wages (the aggregate's mean wage); exposure is the May 2021 employment-weighted mean. df
    indexed by occ with columns emp13, emp19, emp25, wage13, wage19, wage25, emp21, E and any
    further numeric controls (employment-weighted means, May 2019 weights)."""
    g = df.loc[list(members)]
    out = {}
    # every year the panel carries (Paper 2 deviation 2, 2026-11-09: a fixed 07/13/19/25 list left
    # robustness 11's May 2024 end point without emp24/wage24)
    years = sorted({c[3:] for c in df.columns if re.fullmatch(r"emp\d\d", c)} - {"21"})
    for y in years:
        if f"emp{y}" in g:
            out[f"emp{y}"] = g[f"emp{y}"].sum()
        if f"wage{y}" in g:
            out[f"wage{y}"] = np.average(g[f"wage{y}"], weights=g[f"emp{y}"])
    out["emp21"] = g.emp21.sum()
    out["E"] = np.average(g.E, weights=g.emp21)
    for c in df.columns:
        if c.startswith("ctrl_"):
            out[c] = np.average(g[c], weights=g.emp19)
    return pd.Series(out, name=unit)


def long_differences(df: pd.DataFrame, outcome: str, y0: str = "19", y1: str = "25",
                     lag0: str = "13", cpi: dict | None = None) -> pd.DataFrame:
    """Section 6.4: dy = log(y1) - log(y0) and the lagged long difference (lag0 -> y0), for
    employment ("emp") or real mean wage ("wage", deflated by cpi {year: index})."""
    cpi = cpi or {}
    def lv(y):
        v = np.log(df[f"{outcome}{y}"])
        if outcome == "wage" and y in cpi:
            v = v - np.log(cpi[y])
        return v
    return pd.DataFrame({"dy": lv(y1) - lv(y0), "dy_lag": lv(y0) - lv(lag0),
                         "E": df.E, "w": df[f"emp{y0}"]}, index=df.index)


def _wls_last_coef(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    sw = np.sqrt(w)
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return float(b[-1])


def h4_fit(df: pd.DataFrame, outcome: str, group: list, placebo_triples: list[tuple],
           y0: str = "19", y1: str = "25", lag0: str = "13", cpi: dict | None = None,
           controls: list[str] | None = None, alpha: float = 0.05,
           exposure: bool = True) -> dict:
    """Section 6.4: beta_4 for the aggregated group, WLS with May-y0 employment weights, and the
    randomisation p over placebo triples of donors (each aggregated as the group is; the real group
    keeps its own dummy in placebo fits). Exact inverted 95% and 90% intervals; HC1 se shown."""
    controls = controls or []
    others = df.drop(index=list(group))
    base = pd.concat([others, aggregate_units(df, group, "_GROUP").to_frame().T])
    base = base.astype(float)

    def design(frame, dummy_units):
        ld = long_differences(frame, outcome, y0, y1, lag0, cpi)
        X = [np.ones(len(ld)), ld.dy_lag.to_numpy()]
        if exposure:                           # robustness 9 drops the exposure term
            X.insert(1, ld.E.to_numpy())
        X += [frame[c].to_numpy(float) for c in controls]
        for u in dummy_units:
            X.append((ld.index == u).astype(float))
        return np.column_stack(X), ld.dy.to_numpy(), ld.w.to_numpy()

    X, y, w = design(base, ["_GROUP"])
    est = _wls_last_coef(X, y, w)
    # HC1 se of the group dummy (shown, not used for the label)
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    bfull = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    e = yw - Xw @ bfull
    XtXi = np.linalg.pinv(Xw.T @ Xw)
    n, k = Xw.shape
    V = n / (n - k) * XtXi @ (Xw.T * e ** 2) @ Xw @ XtXi
    plac = []
    for trip in placebo_triples:
        rest = base.drop(index=list(trip))
        agg = aggregate_units(df, trip, "_PLAC").to_frame().T.astype(float)
        fr = pd.concat([rest, agg])
        Xp, yp, wp = design(fr, ["_GROUP", "_PLAC"])
        plac.append(_wls_last_coef(Xp, yp, wp))
    plac = np.array(plac)
    return {"est": est, "se_hc1": float(np.sqrt(max(V[-1, -1], 0))), **ri_p(est, plac),
            "ci95": ri_interval_exact(est, plac, alpha), "ci90": ri_interval_exact(est, plac, 0.10),
            "placebo": plac}


def h4_fast(df: pd.DataFrame, outcome: str, group: list, triples: np.ndarray,
            y0: str = "19", y1: str = "25", lag0: str = "13", cpi: dict | None = None,
            alpha: float = 0.05, exposure: bool = True) -> dict:
    """h4_fit without controls, vectorised for the Monte Carlo: with its own dummy, a unit's
    coefficient is its residual from the WLS fit on all other units (the group excluded), and a
    placebo triple's fit drops three rows (a rank-3 downdate). Equal to h4_fit
    (tests/estimators/test_p2_randinf.py)."""
    cpi = cpi or {}
    idx = {o: i for i, o in enumerate(df.index)}
    emp = {y: df[f"emp{y}"].to_numpy(float) for y in (lag0, y0, y1)}
    if outcome == "wage":
        wage = {y: df[f"wage{y}"].to_numpy(float) for y in (lag0, y0, y1)}
    e21 = df.emp21.to_numpy(float)
    E = df.E.to_numpy(float)

    def lvl(members):            # members: (B, m) index array -> dict year -> (B,) log level
        out = {}
        for y in (lag0, y0, y1):
            if outcome == "emp":
                out[y] = np.log(emp[y][members].sum(1))
            else:
                out[y] = (np.log((emp[y][members] * wage[y][members]).sum(1)
                                 / emp[y][members].sum(1)) - np.log(cpi.get(y, 1.0)))
        e = (e21[members] * E[members]).sum(1) / e21[members].sum(1)
        return out, e

    single = np.arange(len(df))[:, None]
    L, Es = lvl(single)
    dy, dl, w = L[y1] - L[y0], L[y0] - L[lag0], emp[y0]
    ex = 1.0 if exposure else 0.0              # robustness 9: exposure term dropped
    X = np.column_stack([np.ones(len(df)), Es, dl]) if exposure else \
        np.column_stack([np.ones(len(df)), dl])
    gi = np.array([idx[o] for o in group])
    rest = np.ones(len(df), bool)
    rest[gi] = False
    A = (X[rest] * w[rest, None]).T @ X[rest]
    c = (X[rest] * w[rest, None]).T @ dy[rest]
    Lg, Eg = lvl(gi[None])
    xg = np.array([1.0, Eg[0], Lg[y0][0] - Lg[lag0][0]] if exposure else
                  [1.0, Lg[y0][0] - Lg[lag0][0]])
    est_ = float(Lg[y1][0] - Lg[y0][0] - xg @ np.linalg.solve(A, c))
    T = np.asarray(triples)
    Xp = X[T]                                   # (B, 3, p)
    Wp = w[T]
    Ap = A[None] - np.einsum("bkp,bk,bkq->bpq", Xp, Wp, Xp)
    cp = c[None] - np.einsum("bkp,bk,bk->bp", Xp, Wp, dy[T])
    bp = np.linalg.solve(Ap, cp[..., None])[..., 0]
    La, Ea = lvl(T)
    xa = (np.column_stack([np.ones(len(T)), Ea, La[y0] - La[lag0]]) if ex else
          np.column_stack([np.ones(len(T)), La[y0] - La[lag0]]))
    plac = (La[y1] - La[y0]) - np.einsum("bp,bp->b", xa, bp)
    return {"est": est_, **ri_p(est_, plac), "ci95": ri_interval_exact(est_, plac, alpha),
            "ci90": ri_interval_exact(est_, plac, 0.10), "placebo": plac}


def donor_triples(df: pd.DataFrame, exclude: list, min_emp: float, n_sets: int,
                  rng: np.random.Generator, size: int = 3) -> list[tuple]:
    """Section 6.4 [Q6]: random placebo groups of `size` donors with May 2019 employment >= min_emp,
    excluding the group's members (and any other listed occupations)."""
    don = df.index[(df.emp19 >= min_emp) & ~df.index.isin(exclude)].to_numpy()
    return [tuple(rng.choice(don, size=size, replace=False)) for _ in range(n_sets)]


def donor_triples_matched(df: pd.DataFrame, exclude: list, min_emp: float, n_sets: int,
                          rng: np.random.Generator, target: float, ratio: float = 2.0,
                          size: int = 3, col: str = "emp19", max_draws: int = 2_000_000
                          ) -> tuple[list[tuple], dict]:
    """H4 placebo triples matched on size (author decision 2026-11-01, 2b; DESIGN.md section
    10.5): donors as `donor_triples` (May 2019 employment >= min_emp, `exclude` left out), and a
    triple qualifies if its summed `col` (May 2019 employment) lies in [target / ratio,
    target x ratio], target = the group's own sum. n_sets random qualifying triples, uniform over
    qualifying triples. Returns (triples, info)."""
    don = df.index[(df.emp19 >= min_emp) & ~df.index.isin(exclude)].to_numpy()
    lo, hi = target / ratio, target * ratio
    sets, drawn = _matched_random_sets(don, df.loc[don, col].to_numpy(float), lo, hi, n_sets,
                                       rng, size, max_draws)
    return sets, {"n_found": len(sets), "candidates": drawn, "window": (lo, hi),
                  "n_donors": len(don)}


# =========================================================================== S5 (10.5)

def _nw_lrv(z: np.ndarray, S: float) -> np.ndarray:
    """Bartlett long-run variance (columns of z are scores), weights 1 - j/S for j < S, divided by
    T (Kiefer-Vogelsang convention)."""
    T = z.shape[0]
    out = z.T @ z / T
    for j in range(1, T):
        wj = 1 - j / S
        if wj <= 0:
            break
        g = z[j:].T @ z[:-j] / T
        out += wj * (g + g.T)
    return out


def hac_ols(X: np.ndarray, y: np.ndarray, S: float, col: int) -> tuple[float, float]:
    """OLS coefficient `col` and its Newey-West se (Bartlett, bandwidth S)."""
    T = len(y)
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    Om = _nw_lrv(X * e[:, None], S)
    V = T * XtXi @ Om @ XtXi
    return float(b[col]), float(np.sqrt(V[col, col]))


@lru_cache(maxsize=64)
def _fixedb_null(key: tuple, S: float, reps: int, seed: int) -> np.ndarray:
    X = _ts_design_from_key(key)
    T = X.shape[0]
    rng = np.random.default_rng(seed)
    XtXi = np.linalg.inv(X.T @ X)
    M = np.eye(T) - X @ XtXi @ X.T
    a = (XtXi @ X.T)[-1]
    ts = np.empty(reps)
    for i0 in range(0, reps, 2000):
        u = rng.standard_normal((min(2000, reps - i0), T))
        e = u @ M
        b = u @ a
        for j in range(len(u)):
            Om = _nw_lrv(X * e[j][:, None], S)
            ts[i0 + j] = abs(b[j]) / np.sqrt(T * (XtXi @ Om @ XtXi)[-1, -1])
    return np.sort(ts)


def fixedb_cv_design(key: tuple, S: float, level: float, reps: int = 20000,
                     seed: int = 20261029) -> float:
    """Fixed-b two-sided critical value for the post-dummy t-statistic of the S5 trend-stationary
    regression: simulated under iid N(0,1) errors on the design itself (key = (t bytes, quarter
    bytes, post mask bytes)), bandwidth S (Kiefer-Vogelsang 2005; the limit does not depend on the
    error process)."""
    return float(np.quantile(_fixedb_null(key, S, reps, seed), level))


def _ts_design(t: np.ndarray, q: np.ndarray, post: np.ndarray) -> np.ndarray:
    Q = np.column_stack([(q == k).astype(float) for k in (2, 3, 4)])
    return np.column_stack([np.ones(len(t)), t - t.mean(), Q, post.astype(float)])


def _ts_design_from_key(key: tuple) -> np.ndarray:
    tb, qb, mask = key
    return _ts_design(np.frombuffer(tb, dtype=float), np.frombuffer(qb, dtype=np.int64),
                      np.frombuffer(mask, dtype=bool))


def pretest_branch(y_fit: np.ndarray, alpha: float = 0.05) -> dict:
    """Section 8 (S5): ADF and KPSS with a trend on 2010Q1-2019Q4 log employment. The trend-
    stationary branch is chosen when ADF rejects a unit root and KPSS does not reject trend
    stationarity, both at alpha; the random-walk-with-drift branch otherwise (decision
    2026-10-29: the text names the two tests but not how they combine). Lags: ADF by AIC
    (statsmodels default maxlag); KPSS automatic bandwidth."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_p = adfuller(y_fit, regression="ct", autolag="AIC")[1]
        kpss_p = kpss(y_fit, regression="ct", nlags="auto")[1]
    ts = adf_p < alpha and kpss_p >= alpha
    return {"branch": "ts" if ts else "rw", "adf_p": float(adf_p), "kpss_p": float(kpss_p)}


def s5_branches(y: pd.Series, delta: float, fit=("2015Q1", "2019Q4"), pre=("2010Q1", "2019Q4"),
                post_start="2023Q1", bw_coef: float = 1.3, fixedb_reps: int = 20000) -> dict:
    """Section 10.5: deviation of the post quarters (2023Q1-latest) from the 2015Q1-2019Q4
    extrapolation, in both pretest branches. y: quarterly log series (PeriodIndex, NSA).
    TS branch: OLS of y on trend, quarter-of-year effects and a post dummy on the fit and post
    quarters; the post coefficient is the mean deviation; Newey-West se with S = 1.3 sqrt T and
    fixed-b critical values for this design. RW branch: drift and quarter effects from the fit
    window's first differences; the level is extrapolated from the last fit quarter; mean
    deviation over the post quarters with variance from the long-run variance of the differences
    (Newey-West, same S rule) over the forecast horizon plus the drift's estimation variance;
    normal critical values. Returns both branches (no headline: author decision 2026-11-01), the
    pretest and its pick, and the ES 3a(4) classification."""
    y = y.sort_index()
    pidx = y.index
    fit_m = (pidx >= pd.Period(fit[0], "Q")) & (pidx <= pd.Period(fit[1], "Q"))
    post_m = pidx >= pd.Period(post_start, "Q")
    use = fit_m | post_m
    yy = y[use].to_numpy(float)
    t = np.array([(p - pidx[0]).n for p in pidx[use]], float)
    q = np.array([p.quarter for p in pidx[use]])
    X = _ts_design(t, q, post_m[use])
    T = len(yy)
    S = bw_coef * np.sqrt(T)
    est, se = hac_ols(X, yy, S, X.shape[1] - 1)
    key = (t.tobytes(), q.astype(np.int64).tobytes(), post_m[use].tobytes())
    cv95 = fixedb_cv_design(key, S, 0.95, fixedb_reps)
    cv90 = fixedb_cv_design(key, S, 0.90, fixedb_reps)
    null = _fixedb_null(key, S, fixedb_reps, 20261029)       # the draws behind cv95 and cv90
    p_ts = float(np.mean(null >= abs(est) / se)) if se > 0 else float("nan")
    ts = {"est": est, "se": se, "ci95": (est - cv95 * se, est + cv95 * se),
          "ci90": (est - cv90 * se, est + cv90 * se), "cv95": cv95, "S": S, "T": T,
          "p": p_ts}
    # RW with drift
    yf = y[fit_m]
    dy = np.diff(yf.to_numpy(float))
    qd = np.array([p.quarter for p in yf.index[1:]])
    D = np.column_stack([(qd == k).astype(float) for k in (1, 2, 3, 4)])
    sq = np.linalg.lstsq(D, dy, rcond=None)[0]          # quarter-specific mean differences
    mu = sq.mean()
    e = dy - D @ sq
    Td = len(dy)
    om2 = float(_nw_lrv(e[:, None], bw_coef * np.sqrt(Td))[0, 0])
    last = yf.index[-1]
    ypost = y[post_m]
    h = np.array([(p - last).n for p in ypost.index])
    # seasonal path: cumulative quarter effects relative to the drift
    sdev = sq - mu
    cum = []
    for p in ypost.index:
        steps = [((last + j).quarter) for j in range(1, (p - last).n + 1)]
        cum.append(sum(sdev[s - 1] for s in steps))
    fc = yf.iloc[-1] + mu * h + np.array(cum)
    devs = ypost.to_numpy(float) - fc
    rw_est = float(devs.mean())
    H = len(h)
    Hm = np.minimum.outer(h, h)
    var = om2 * Hm.sum() / H ** 2 + (h.mean() ** 2) * om2 / Td
    rw_se = float(np.sqrt(var))
    rw = {"est": rw_est, "se": rw_se, "ci95": (rw_est - Z975 * rw_se, rw_est + Z975 * rw_se),
          "ci90": (rw_est - Z95 * rw_se, rw_est + Z95 * rw_se),
          "p": float(2 * stats.norm.sf(abs(rw_est) / rw_se)) if rw_se > 0 else float("nan")}
    pre_m = (pidx >= pd.Period(pre[0], "Q")) & (pidx <= pd.Period(pre[1], "Q"))
    pt = pretest_branch(y[pre_m].to_numpy(float))
    cls = pretest_matters({"est": ts["est"], "ci": ts["ci95"]},
                          {"est": rw["est"], "ci": rw["ci95"]}, delta)
    # both branches are always reported side by side; the pretest's pick is reported but is no
    # headline (author decision 2026-11-01, 3a; DESIGN.md section 10.7)
    return {"ts": ts, "rw": rw, "pretest": pt, "matters": cls}


# =========================================================================== reporting

def margin_position(ci, delta) -> dict | None:
    """ES rule 3a(4) / rule 8: where an interval lies relative to 0 and (-delta, +delta)."""
    if ci is None or delta is None or not (np.isfinite(ci[0]) and np.isfinite(ci[1])):
        return None
    lo, hi = float(ci[0]), float(ci[1])
    return {"excludes_zero": "+" if lo > 0 else "-" if hi < 0 else "none",
            "inside": bool(-delta < lo and hi < delta),
            "beyond": "+" if lo >= delta else "-" if hi <= -delta else "none"}


def pretest_matters(a: dict, b: dict, delta) -> dict:
    """ES rule 3a(4): "does not matter" if the two branches' estimates and both interval endpoints
    differ by at most delta, the sign agrees (a flip with both inside (-delta, delta) counts as
    agreement and is flagged), and the interval's position is the same; else "matters". Same rule
    as ailabor.analysis.p1_rates.pretest_matters (tested equal)."""
    if delta is None:
        return {"classification": "unclassified", "reason": "no margin fixed"}
    vals = [a.get("est"), b.get("est"), *(a.get("ci") or (None, None)),
            *(b.get("ci") or (None, None))]
    if not all(v is not None and np.isfinite(v) for v in vals):
        return {"classification": "unclassified", "reason": "a branch has no estimate or interval"}
    ea, eb, la, ha, lb, hb = (float(v) for v in vals)
    d_est, d_lo, d_hi = abs(ea - eb), abs(la - lb), abs(ha - hb)
    flip = bool(np.sign(ea) != np.sign(eb))
    flip_inside = bool(flip and abs(ea) < delta and abs(eb) < delta)
    pa, pb = margin_position((la, ha), delta), margin_position((lb, hb), delta)
    ok = (d_est <= delta and d_lo <= delta and d_hi <= delta and (not flip or flip_inside)
          and pa == pb)
    return {"classification": "does not matter" if ok else "matters", "delta": float(delta),
            "diff_est": d_est, "diff_lo": d_lo, "diff_hi": d_hi, "sign_flip": flip,
            "sign_flip_inside_margin": flip_inside, "position_a": pa, "position_b": pb}


def holm(p: list[float]) -> np.ndarray:
    """Section 7: Holm-adjusted p-values (valid under any dependence)."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh(p: list[float]) -> np.ndarray:
    """Section 7: Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)[::-1]
    q = np.empty(m)
    run = 1.0
    for r, i in enumerate(o):
        rank = m - r
        run = min(run, p[i] * m / rank)
        q[i] = run
    return q


def label(p_adj: float, ci90: tuple, delta: float, secondary: bool = False) -> str:
    """Section 2: "detected" (adjusted p < 0.05; secondary q < 0.10), "no difference of practical
    size" (90% interval inside (-delta, delta)), or "inconclusive". Detected takes precedence."""
    if p_adj < (0.10 if secondary else 0.05):
        return "detected"
    if -delta < ci90[0] and ci90[1] < delta:
        return "no difference of practical size"
    return "inconclusive"


def mde(se: float, df: float | None = None, alpha: float = 0.05, power: float = 0.80) -> float:
    """Section 12: minimum detectable effect at 80% power, two-sided alpha."""
    if df is None:
        return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se)
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * se)


def look_alpha(looks: int, alpha: float = 0.05) -> float:
    """Section 15 (RP R1): Bonferroni level per planned look."""
    return alpha / looks


# =========================================================================== section 11

def j1_jobs(emp: np.ndarray, s24: np.ndarray, E: np.ndarray, beta: float, se: float,
            groups: np.ndarray | None = None, wage: np.ndarray | None = None, draws: int = 4000,
            rng: np.random.Generator | None = None) -> dict:
    """Section 11, H1: J1 = sum_o emp_o s_o,2024 (1 - exp(-beta E_o)) (and the wage bill with the
    occupation mean wage), with intervals from normal draws of beta. By group if given."""
    rng = rng or np.random.default_rng(11)
    bs = rng.normal(beta, se, draws)
    groups = np.zeros(len(emp), int) if groups is None else np.asarray(groups)
    out = {}
    for gval in np.unique(groups):
        m = groups == gval

        def f(b, m=m):
            return np.sum(emp[m] * s24[m] * (1 - np.exp(-b * E[m])))

        J = np.array([f(b) for b in bs])
        r = {"jobs": float(f(beta)), "jobs_ci95": tuple(np.quantile(J, [0.025, 0.975]))}
        if wage is not None:
            def fw(b, m=m):
                return np.sum(emp[m] * wage[m] * s24[m] * (1 - np.exp(-b * E[m])))

            W = np.array([fw(b) for b in bs])
            r.update({"wage_bill": float(fw(beta)),
                      "wage_bill_ci95": tuple(np.quantile(W, [0.025, 0.975]))})
        out[gval.item() if hasattr(gval, "item") else gval] = r
    return out


def h2_shelter(theta: float, sd: float = 0.21) -> float:
    """Section 11, H2: the percentile of the cross-occupation exposure distribution (normal
    approximation, sd 0.21) at the median shifted by theta: theta = -0.10 gives about 31."""
    return float(100 * stats.norm.cdf(theta / sd))


def h3_jobs(emp: float, share_new: float, beta3: float) -> float:
    """Section 11, H3: software employment x new-title share x (exp(beta_3) - 1)."""
    return float(emp * share_new * (np.exp(beta3) - 1))


def h4_dollars(emp19: float, wage: float, b_emp: float, b_wage: float) -> dict:
    """Section 11, H4: jobs = emp (exp(b_emp) - 1); wage bill = jobs x wage + emp x wage x
    (exp(b_wage) - 1)."""
    jobs = emp19 * (np.exp(b_emp) - 1)
    return {"jobs": float(jobs), "wage_bill": float(jobs * wage + emp19 * wage * (np.exp(b_wage) - 1))}
