"""Paper 1: rate, shape, break and forecast estimators for a monthly cost series
(preregistration/p1_task_cost.md, sections 6-8 and 10). Pure functions of a series; no data access.

A series is a pandas Series of real cost c_t (levels, > 0) indexed by month labels "YYYY-MM".
Missing months are absent (never interpolated): regressions use the month number as t, and
differences use adjacent months only (section 6.1). Rates are g = -12 x (monthly slope of ln c),
log points per year, so a falling cost has g > 0.

Inference (section 6.1, B9):
  (3) ln c_t = a - (g/12) t + u_t: OLS, Newey-West (Bartlett) with bandwidth S = 1.3 sqrt(T) and
      fixed-b critical values at b = S/T, simulated for the regression's own design (fixedb_null);
      EWC with nu = 0.4 T^(2/3) and t(nu) critical values; Andrews (1991) bandwidth as a check.
  (4) Delta ln c_t = -g/12 + e_t: mean of adjacent differences, Newey-West with S = 1.3 sqrt(m)
      and fixed-b critical values for the mean.
  The interval behind every verdict is the union of the 90% intervals from (3) and (4). The
  matching p-value (union_p) is the larger of the two when the two estimates have the same sign
  and 1 when they differ, so p < alpha exactly when the union (1 - alpha) interval excludes 0 on
  one side: both tests reject in the same direction.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

# --- series helpers ------------------------------------------------------------------------------


def month_index(idx) -> np.ndarray:
    """Section 6.1: month labels -> integer month numbers (year * 12 + month - 1). Month labels
    "YYYY-MM" -> integer month numbers (year * 12 + month - 1)."""
    p = pd.PeriodIndex(pd.Index(idx).astype(str), freq="M")
    return (p.year * 12 + p.month - 1).to_numpy()


def logt(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Section 6.1: (t, ln c), t in months since the first observed month; missing months stay
    missing. (t, ln c) with t in months since the first observed month; NaN and non-positive
    dropped."""
    s = series[(series > 0) & series.notna()].sort_index()
    m = month_index(s.index)
    return (m - m[0]).astype(float), np.log(s.to_numpy(float))


def adjacent_diffs(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Section 6.1, eq. (4): differences of adjacent months only. First differences of adjacent
    months only; returns (t of the later month, Delta y)."""
    ok = np.diff(t) == 1
    return t[1:][ok], np.diff(y)[ok]


# --- long-run variance and fixed-b ---------------------------------------------------------------

def bartlett_lrv(z: np.ndarray, S: float) -> np.ndarray:
    """Section 6.1, eq. (3). Bartlett long-run variance of z along the last axis, weights 1 - j/S
    for j < S, with
    autocovariances divided by T (Kiefer-Vogelsang convention). z is not demeaned (OLS scores
    already sum to zero)."""
    z = np.atleast_2d(z)
    T = z.shape[-1]
    n = 1 << int(np.ceil(np.log2(2 * T)))
    f = np.fft.rfft(z, n)
    ac = np.fft.irfft(f * np.conj(f), n)[..., :T] / T
    j = np.arange(T)
    w = np.clip(1.0 - j / S, 0.0, None) if S > 0 else (j == 0).astype(float)
    return ac[..., 0] + 2.0 * (ac[..., 1:] * w[1:]).sum(-1)


def ewc_lrv(z: np.ndarray, B: int) -> np.ndarray:
    """Section 6.1 (EWC alongside eq. 3). Equal-weighted cosine LRV (Lazarus-Lewis-Stock-Watson
    2018): mean of B squared cosine
    projections sqrt(2/T) sum_t z_t cos(pi j (t - 1/2) / T)."""
    z = np.atleast_2d(z)
    T = z.shape[-1]
    t = np.arange(1, T + 1)
    C = np.sqrt(2.0 / T) * np.cos(np.pi * np.outer(np.arange(1, B + 1), t - 0.5) / T)
    return ((z @ C.T) ** 2).mean(-1)


def design(kind: str, t: np.ndarray) -> tuple[np.ndarray, int]:
    """Sections 6.1 and 7, eqs. (3)-(6). Regressors and the index of the tested coefficient. mean:
    (4); trend: (3) and (6);
    quad: (5) with tau = (t - mean t) / 12."""
    one = np.ones_like(t, dtype=float)
    if kind == "mean":
        return one[:, None], 0
    if kind == "trend":
        return np.column_stack([one, t]), 1
    if kind == "quad":
        tau = (t - t.mean()) / 12.0
        return np.column_stack([one, tau, tau**2]), 2
    raise ValueError(kind)


def _score_weights(X: np.ndarray, c: int) -> np.ndarray:
    """Row c of (X'X)^-1 X': beta_c - beta_c0 = a'u, and the HAC variance is T * LRV(a_t u_t)."""
    return np.linalg.solve(X.T @ X, X.T)[c]


FIXEDB_CACHE = "data/interim/p1/fixedb_null.npz"   # derived, deterministic (seeded); see warm()
# Tracked record of the cache's content hash and simulation settings, frozen with the tag and
# checked by the real-data runner (p1_run.check_frozen), so the cache cannot change unseen.
FIXEDB_RECORD = "config/taskcost_fixedb_null.yaml"
FIXEDB_N = (5, 80)            # series lengths cached: b = 1.3 / sqrt(n), n = 5..80


@lru_cache(maxsize=1)
def fixedb_settings() -> tuple[int, int, int]:
    """Section 6.1: (T, reps, seed) of the fixed-b null simulation, read from
    config/taskcost_prereg.yaml (inference.fixedb_sim), so the frozen config governs them."""
    import yaml

    from ailabor.utils import io
    c = yaml.safe_load((io.ROOT / "config" / "taskcost_prereg.yaml").read_text())["inference"]
    f = c["fixedb_sim"]
    return int(f["T"]), int(f["reps"]), int(f["seed"])


def _params_key() -> str:
    T, reps, seed = fixedb_settings()
    return f"params|T={T}|reps={reps}|seed={seed}"


@lru_cache(maxsize=1)
def _disk_cache() -> dict:
    """The on-disk cache, used only if it was built with the configured settings."""
    from ailabor.utils import io
    f = io.ROOT / FIXEDB_CACHE
    if not f.exists():
        return {}
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    if _params_key() not in d:
        return {}
    return {k: v for k, v in d.items() if not k.startswith("params|")}


def _key(kind: str, b: float) -> str:
    return f"{kind}|{b:.6f}"


def cache_jobs() -> list[tuple[str, float]]:
    return [(k, round(1.3 / np.sqrt(n), 6)) for k in ("mean", "trend", "quad")
            for n in range(FIXEDB_N[0], FIXEDB_N[1] + 1)]


def cache_digest(d: dict) -> str:
    """sha256 of the cache's content (sorted keys, float64 bytes); independent of the zip
    container, whose timestamps change on every write."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(d):
        h.update(k.encode())
        h.update(np.ascontiguousarray(d[k], dtype="<f8").tobytes())
    return h.hexdigest()


def _simulate_cache(n_jobs: int = 12) -> dict:
    from joblib import Parallel, delayed
    jobs = cache_jobs()
    res = Parallel(n_jobs=min(n_jobs, 12))(delayed(_fixedb_sim)(k, b) for k, b in jobs)
    return {_key(k, b): r for (k, b), r in zip(jobs, res, strict=True)}


def warm(n_jobs: int = 12, record: bool = True) -> str:
    """Section 6.1: precompute fixedb_null for every design and series length n = 5..80
    (b = 1.3 / sqrt(n)) with the configured settings, save it to FIXEDB_CACHE and (record=True)
    write its content hash to the tracked FIXEDB_RECORD. Identical to computing on demand (same
    seed). Returns the digest."""
    import yaml

    from ailabor.utils import io
    d = _simulate_cache(n_jobs)
    (io.ROOT / FIXEDB_CACHE).parent.mkdir(parents=True, exist_ok=True)
    np.savez(io.ROOT / FIXEDB_CACHE, **d, **{_params_key(): np.zeros(1)})
    _disk_cache.cache_clear()
    dig = cache_digest(d)
    if record:
        T, reps, seed = fixedb_settings()
        (io.ROOT / FIXEDB_RECORD).write_text(
            "# Content sha256 of data/interim/p1/fixedb_null.npz (fixed-b null distributions,\n"
            "# preregistration/p1_task_cost.md section 6.1), written by\n"
            "# `python -m ailabor.analysis.taskcost_rates`. Frozen with the tag; the real-data runner\n"
            "# refuses to run if the cache's content differs (p1_run.check_frozen).\n"
            + yaml.safe_dump({"sha256": dig, "T": T, "reps": reps, "seed": seed,
                              "n": list(FIXEDB_N), "designs": ["mean", "trend", "quad"]},
                             sort_keys=False))
    return dig


def verify_cache(rebuild: bool = True, n_jobs: int = 12) -> str:
    """Section 0, step 5: the cache's content hash must equal the tracked record and its settings
    the config. A missing cache is rebuilt deterministically (rebuild=True) and then checked.
    Raises RuntimeError on any mismatch; returns the digest."""
    import yaml

    from ailabor.utils import io
    rec = yaml.safe_load((io.ROOT / FIXEDB_RECORD).read_text())
    T, reps, seed = fixedb_settings()
    if (rec["T"], rec["reps"], rec["seed"]) != (T, reps, seed) or tuple(rec["n"]) != FIXEDB_N:
        raise RuntimeError(f"{FIXEDB_RECORD} settings differ from config inference.fixedb_sim")
    d = _disk_cache()
    if not d:
        if not rebuild:
            raise RuntimeError(f"{FIXEDB_CACHE} missing or built with other settings")
        warm(n_jobs, record=False)
        d = _disk_cache()
    dig = cache_digest(d)
    if dig != rec["sha256"]:
        raise RuntimeError(f"{FIXEDB_CACHE} content differs from {FIXEDB_RECORD}")
    return dig


@lru_cache(maxsize=256)
def fixedb_null(kind: str, b: float) -> np.ndarray:
    """Section 6.1: sorted |t| under the fixed-b null (see _fixedb_sim), from the on-disk cache
    when present (and built with the configured settings)."""
    hit = _disk_cache().get(_key(kind, b))
    return hit if hit is not None else _fixedb_sim(kind, b)


def _fixedb_sim(kind: str, b: float, T: int | None = None, reps: int | None = None,
                seed: int | None = None) -> np.ndarray:
    """Section 6.1 (fixed-b critical values, Kiefer-Vogelsang 2005). Sorted |t| under the fixed-b
    null: Bartlett NW t-statistic for the tested coefficient of
    `design(kind)` at bandwidth S = b T, with iid N(0,1) errors and T large (the fixed-b limit is
    the same for any error process satisfying an FCLT). Used for critical values and p-values.
    T, reps and seed default to config inference.fixedb_sim."""
    T0, reps0, seed0 = fixedb_settings()
    T, reps, seed = T or T0, reps or reps0, seed or seed0
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    X, c = design(kind, t)
    a = _score_weights(X, c)
    M = np.eye(T) - X @ np.linalg.solve(X.T @ X, X.T)
    out = []
    for k in range(0, reps, 5000):
        u = rng.standard_normal((min(5000, reps - k), T))
        uh = u @ M
        lrv = bartlett_lrv(uh * a, b * T)
        out.append(np.abs(u @ a) / np.sqrt(T * lrv))
    return np.sort(np.concatenate(out))


def fixedb_cv(kind: str, b: float, level: float = 0.90) -> float:
    """Section 6.1: fixed-b two-sided critical value, the level quantile of |t|. Two-sided critical
    value: the level quantile of |t|."""
    null = fixedb_null(kind, round(b, 6))
    return float(np.quantile(null, level))


def fixedb_p(kind: str, b: float, tstat: float) -> float:
    """Section 6.1: fixed-b p-value, the simulated tail share of |t|."""
    null = fixedb_null(kind, round(b, 6))
    k = len(null) - np.searchsorted(null, abs(tstat), side="left")
    return float((k + 1) / (len(null) + 1))


# --- rate estimators (section 6.1) ---------------------------------------------------------------

def union_p(est_a: float, p_a: float, est_b: float, p_b: float) -> float:
    """Section 2 / 6.1 [B9]: p-value consistent with the union interval. Two-sided p of a
    symmetric test is twice the one-sided p in the direction of the estimate; the union excludes
    0 only if both tests reject in the same direction, so p = max(p_a, p_b) when the estimates
    share a sign and 1 when they do not."""
    if not (np.isfinite(p_a) and np.isfinite(p_b)):
        return np.nan
    if np.sign(est_a) != np.sign(est_b):
        return 1.0
    return float(max(p_a, p_b))


def hac_reg(t: np.ndarray, y: np.ndarray, kind: str, coef: float, cfg_inf: dict,
            level: float = 0.90) -> dict:
    """Section 6.1, eqs. (3)-(6). OLS of y on design(kind, t); the tested coefficient times `coef`
    is the estimand (e.g.
    -12 for g). Returns NW fixed-b, EWC and Andrews-bandwidth inference for it."""
    n = len(y)
    X, c = design(kind, t)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    a = _score_weights(X, c)
    z = a * u
    S = cfg_inf.get("nw_bandwidth_coef", 1.3) * np.sqrt(n)
    b = S / n
    se = float(np.sqrt(n * bartlett_lrv(z, S)[0]))
    est = coef * beta[c]
    se_e = abs(coef) * se
    cv = fixedb_cv(kind, b, level)
    p = fixedb_p(kind, b, est / se_e) if se_e > 0 else np.nan
    nu = max(1, round(cfg_inf.get("ewc_nu_coef", 0.4) * n ** (2 / 3)))
    se_ewc = abs(coef) * float(np.sqrt(n * ewc_lrv(z, nu)[0]))
    cv_ewc = stats.t.ppf(0.5 + level / 2, nu)
    # Andrews (1991) AR(1) plug-in bandwidth for the Bartlett kernel, normal critical values.
    rho = float(np.clip(np.corrcoef(z[:-1], z[1:])[0, 1], -0.97, 0.97)) if n > 3 else 0.0
    a1 = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    S_and = max(1.0, 1.1447 * (a1 * n) ** (1 / 3))
    se_and = abs(coef) * float(np.sqrt(n * bartlett_lrv(z, S_and)[0]))
    zc = stats.norm.ppf(0.5 + level / 2)
    return {"est": float(est), "se": se_e, "b": b, "S": S, "cv": cv,
            "ci": (est - cv * se_e, est + cv * se_e), "p": p,
            "se_ewc": se_ewc, "nu_ewc": nu, "ci_ewc": (est - cv_ewc * se_ewc, est + cv_ewc * se_ewc),
            "p_ewc": float(2 * stats.t.sf(abs(est / se_ewc), nu)) if se_ewc > 0 else np.nan,
            "S_andrews": S_and, "se_andrews": se_and,
            "ci_andrews": (est - zc * se_and, est + zc * se_and),
            "resid": u, "beta": beta, "n": n}


def rate(series: pd.Series, cfg_inf: dict, level: float = 0.90) -> dict:
    """Section 6.1, eqs. (3) and (4) [B9]. g from (3) and (4), their intervals, the union interval
    and its p-value (B9)."""
    t, y = logt(series)
    out = {"T": len(y), "first": str(series.dropna().index.min()) if len(y) else None,
           "last": str(series.dropna().index.max()) if len(y) else None}
    if len(y) < 5:
        return {**out, "g": np.nan, "ci_union": (np.nan, np.nan), "p_union": np.nan}
    r3 = hac_reg(t, y, "trend", -12.0, cfg_inf, level)
    td, d = adjacent_diffs(t, y)
    r4 = hac_reg(td, d, "mean", -12.0, cfg_inf, level) if len(d) >= 4 else None
    out.update({"g": r3["est"], "se3": r3["se"], "b3": r3["b"], "cv3": r3["cv"], "ci3": r3["ci"],
                "p3": r3["p"], "se_ewc": r3["se_ewc"], "nu_ewc": r3["nu_ewc"],
                "ci_ewc": r3["ci_ewc"], "p_ewc": r3["p_ewc"], "S_andrews": r3["S_andrews"],
                "se_andrews": r3["se_andrews"], "ci_andrews": r3["ci_andrews"]})
    if r4 is None:
        out.update({"g4": np.nan, "ci4": (np.nan, np.nan), "p4": np.nan,
                    "ci_union": r3["ci"], "p_union": np.nan, "m": len(d)})
        return out
    out.update({"g4": r4["est"], "se4": r4["se"], "b4": r4["b"], "cv4": r4["cv"], "ci4": r4["ci"],
                "p4": r4["p"], "m": len(d)})
    out["ci_union"] = (min(r3["ci"][0], r4["ci"][0]), max(r3["ci"][1], r4["ci"][1]))
    out["p_union"] = union_p(r3["est"], r3["p"], r4["est"], r4["p"])
    return out


def endpoint_rate(series: pd.Series) -> float:
    """Section 9, robustness 12. Robustness 12: from the mean ln c of the first and last three
    observed months."""
    t, y = logt(series)
    if len(y) < 6:
        return np.nan
    return float(-12 * (y[-3:].mean() - y[:3].mean()) / (t[-3:].mean() - t[:3].mean()))


def rubin(point: dict, draws: list[dict], cfg_inf: dict, level: float = 0.90,
          keys=(("g", "se3", "b3", "trend"), ("g4", "se4", "b4", "mean"))) -> dict:
    """Section 6.2: V = mean of the draws' HAC variances + (1 + 1/B) x between-draw variance, for
    each of (3) and (4); critical values as in section 6.1; union interval and p as in rate()."""
    out = {}
    cis, ps, ests = [], [], []
    for est_k, se_k, b_k, kind in keys:
        e = np.array([d.get(est_k, np.nan) for d in draws], float)
        v = np.array([d.get(se_k, np.nan) for d in draws], float) ** 2
        ok = np.isfinite(e) & np.isfinite(v)
        if ok.sum() < 2 or not np.isfinite(point.get(est_k, np.nan)):
            return {"rubin": None}
        B = ok.sum()
        vb = e[ok].var(ddof=1)
        V = v[ok].mean() + (1 + 1 / B) * vb
        se = float(np.sqrt(V))
        est = point[est_k]
        cv = fixedb_cv(kind, point[b_k], level)
        cis.append((est - cv * se, est + cv * se))
        ps.append(fixedb_p(kind, point[b_k], est / se))
        ests.append(est)
        out[est_k] = {"se_rubin": se, "share_between": float((1 + 1 / B) * vb / V),
                      "ci": cis[-1], "p": ps[-1], "draws": int(B), "mean_draws": float(e[ok].mean())}
    out["ci_union"] = (min(c[0] for c in cis), max(c[1] for c in cis))
    out["p_union"] = union_p(ests[0], ps[0], ests[1], ps[1])
    return out


# --- decision rules (sections 2 and 7) -----------------------------------------------------------

def holm(p: np.ndarray) -> np.ndarray:
    """Section 2 [B16]: Holm step-down adjusted p-values (NaN entries stay NaN and do not count).
    Holm step-down adjusted p-values (NaN entries stay NaN and do not count)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = len(q)
    order = np.argsort(q)
    adj = np.maximum.accumulate((n - np.arange(n)) * q[order])
    res = np.empty(n)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def bh(p: np.ndarray) -> np.ndarray:
    """Section 9: Benjamini-Hochberg q-values for the secondary sets (NaN entries stay NaN).
    Benjamini-Hochberg q-values (NaN entries stay NaN)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = len(q)
    if n == 0:
        return out
    order = np.argsort(q)
    v = q[order] * n / np.arange(1, n + 1)
    v = np.minimum.accumulate(v[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(v, 1.0)
    out[ok] = res
    return out


LABELS = {"rate": ("decline detected", "rise detected", "no change of practical size"),
          "gap": ("per-task falls faster than per-token", "per-task falls slower than per-token",
                  "no gap of practical size"),
          "shape": ("accelerating", "decelerating", "constant rate")}


def decide(est: float, ci: tuple, p_adj: float, delta: float, kind: str = "rate",
           alpha: float = 0.05) -> str:
    """Section 2 (H1, H2, H4) and section 7 (H5), under the union rule [B9]. A change is
    detected only if the adjusted p < alpha AND the union interval excludes 0; its sign is the
    side of 0 the union interval lies on (so both estimates agree in sign; union_p gives p = 1
    when they do not). Positive = decline (g), per-task falling faster (Gamma), or accelerating
    (kappa)."""
    pos, neg, flat = LABELS[kind]
    if not np.isfinite(est) or not np.isfinite(ci[0]):
        return "inconclusive"
    if np.isfinite(p_adj) and p_adj < alpha and (ci[0] > 0 or ci[1] < 0):
        return pos if ci[0] > 0 else neg
    if -delta < ci[0] and ci[1] < delta:
        return flat
    return "inconclusive"


# --- reporting (section 2a; ES rules 8 and 3a, author decision 2026-10-26) -----------------------
# Reporting fields only: nothing here enters a decision rule, an alpha, a Delta or a test.

RATE_KEYS = (("g", "se3", "b3", "trend"), ("g4", "se4", "b4", "mean"))
KAPPA_KEYS = (("kappa5", "se5", "b5", "quad"), ("kappa6", "se6", "b6", "trend"))


def union_at(point: dict, level: float, keys=RATE_KEYS) -> tuple:
    """Section 2a: the union interval at another level (95%), from the estimates, SEs and
    bandwidth ratios rate() or kappa() already stored, with the same fixed-b null as the 90%
    interval (no new simulation). (NaN, NaN) when either part is missing."""
    cis = []
    for est_k, se_k, b_k, kind in keys:
        est, se, b = (point.get(k, np.nan) for k in (est_k, se_k, b_k))
        if not all(np.isfinite(x) for x in (est, se, b)):
            return (np.nan, np.nan)
        cv = fixedb_cv(kind, b, level)
        cis.append((est - cv * se, est + cv * se))
    return (min(c[0] for c in cis), max(c[1] for c in cis))


def margin_position(ci, delta) -> dict | None:
    """Section 2a / ES rule 3a(4): where an interval lies relative to 0 and (-delta, +delta).
    excludes_zero: "+" (lower bound > 0), "-" (upper bound < 0) or "none"; inside: within
    (-delta, +delta); beyond: "+" (lower bound >= delta), "-" (upper bound <= -delta) or "none".
    None when the interval or delta is missing."""
    if ci is None or delta is None or not (np.isfinite(ci[0]) and np.isfinite(ci[1])):
        return None
    lo, hi = float(ci[0]), float(ci[1])
    return {"excludes_zero": "+" if lo > 0 else "-" if hi < 0 else "none",
            "inside": bool(-delta < lo and hi < delta),
            "beyond": "+" if lo >= delta else "-" if hi <= -delta else "none"}


def pretest_matters(a: dict, b: dict, delta) -> dict:
    """Section 2a / ES rule 3a(4): does a pretest matter for a finding? a and b are the two
    branches, each {"est": point estimate, "ci": (lo, hi)}. "does not matter" if the estimates
    and both interval endpoints differ by at most delta, the sign is the same (a sign flip with
    both estimates inside (-delta, +delta) counts as agreement and is flagged), and the interval's
    position relative to 0 and +-delta is the same; otherwise "matters". "unclassified" when delta
    or either branch's estimate or interval is missing."""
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


# --- trend shape (section 7)---------------------------------------------------------------------

def kappa(series: pd.Series, cfg_inf: dict, level: float = 0.90) -> dict:
    """Section 7, eqs. (5) and (6) [B11]. kappa, the change in the decline rate per year: (5)
    quadratic, kappa = -2 b2 (tau in
    years); (6) Delta ln c on tau, kappa = -12 delta. Union interval, p = union_p of the two."""
    t, y = logt(series)
    if len(y) < 6:
        return {"kappa5": np.nan, "kappa6": np.nan, "ci_union": (np.nan, np.nan), "p": np.nan}
    r5 = hac_reg(t, y, "quad", -2.0, cfg_inf, level)
    td, d = adjacent_diffs(t, y)
    out = {"kappa5": r5["est"], "se5": r5["se"], "b5": r5["b"], "ci5": r5["ci"], "p5": r5["p"],
           "T": len(y)}
    if len(d) < 5:
        return {**out, "kappa6": np.nan, "ci_union": r5["ci"], "p": np.nan}
    tau = (td - t.mean()) / 12.0
    r6 = hac_reg(tau, d, "trend", -12.0, cfg_inf, level)
    out.update({"kappa6": r6["est"], "se6": r6["se"], "b6": r6["b"], "ci6": r6["ci"], "p6": r6["p"],
                "ci_union": (min(r5["ci"][0], r6["ci"][0]), max(r5["ci"][1], r6["ci"][1])),
                "p": union_p(r5["est"], r5["p"], r6["est"], r6["p"])})
    return out


# --- breaks (section 7, M3) ----------------------------------------------------------------------

def _ssr_rows(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    M = np.eye(X.shape[0]) - X @ np.linalg.pinv(X)
    R = Y @ M
    return (R * R).sum(-1)


def break_grid(n: int, trim: float) -> range:
    """Section 7 (M3), 15% trimming. Candidate break positions: the last observation of the first
    segment, i = h-1 .. n-h-1
    with h = floor(trim n) (strucchange's Fstats convention, from = trim)."""
    h = int(np.floor(trim * n))
    return range(h - 1, n - h - 1 + 1) if h >= 2 else range(1, n - 2)


def supf_stats(t: np.ndarray, Y: np.ndarray, trim: float, kind: str = "kink") -> np.ndarray:
    """Section 7 (M3). F statistics (rows of Y x candidate breaks). kink: a continuous change in
    slope,
    y = a + b t + c (t - t_i)_+, F = (SSR0 - SSR1) / (SSR1 / (n - 3)) (one restriction).
    full: intercept and slope change (strucchange Fstats on y ~ t), F = (SSR0 - SSR1) /
    (SSR1 / (n - 4)), not divided by the number of restrictions (strucchange's scaling)."""
    Y = np.atleast_2d(Y)
    n = len(t)
    X0 = np.column_stack([np.ones(n), t])
    s0 = _ssr_rows(Y, X0)
    out = []
    for i in break_grid(n, trim):
        if kind == "kink":
            X1 = np.column_stack([X0, np.clip(t - t[i], 0, None)])
            k = 3
        else:
            D = (np.arange(n) > i).astype(float)
            X1 = np.column_stack([X0, D, D * t])
            k = 4
        s1 = _ssr_rows(Y, X1)
        out.append((s0 - s1) / (s1 / (n - k)))
    return np.column_stack(out)


def supf_test(series: pd.Series, trim: float, B: int, rng: np.random.Generator) -> dict:
    """Section 7 (M3). Andrews sup-F for a slope change at an unknown date (continuous kink), with a
    bootstrap
    p-value under M1: AR(1)-sieve resampling of the M1 residuals (innovations recentred)."""
    t, y = logt(series)
    n = len(y)
    if n < 10:
        return {"supF": np.nan, "p_boot": np.nan}
    F = supf_stats(t, y, trim)[0]
    grid = list(break_grid(n, trim))
    i = grid[int(np.argmax(F))]
    X0 = np.column_stack([np.ones(n), t])
    b0 = np.linalg.lstsq(X0, y, rcond=None)[0]
    u = y - X0 @ b0
    rho = float(np.clip(np.dot(u[1:], u[:-1]) / np.dot(u[:-1], u[:-1]), -0.99, 0.99))
    e = u[1:] - rho * u[:-1]
    e = e - e.mean()
    Ystar = np.empty((B, n))
    ustar = rng.choice(u, B)
    Ystar[:, 0] = ustar
    for k in range(1, n):
        ustar = rho * ustar + rng.choice(e, B)
        Ystar[:, k] = ustar
    Ystar += X0 @ b0
    Fb = supf_stats(t, Ystar, trim).max(1)
    X1 = np.column_stack([X0, np.clip(t - t[i], 0, None)])
    b1 = np.linalg.lstsq(X1, y, rcond=None)[0]
    return {"supF": float(F.max()), "p_boot": float((1 + (Fb >= F.max()).sum()) / (B + 1)),
            "rho_ar1_resid": rho, "T": n,
            "break_index": int(i), "break_t": float(t[i]),
            "g_before": float(-12 * b1[1]), "g_after": float(-12 * (b1[1] + b1[2])),
            "F_full_sup": float(supf_stats(t, y, trim, "full")[0].max())}


def supf_size_at(grid: pd.DataFrame, rho: float, T: int) -> dict:
    """Section 2a (author decision 2026-10-26): the K5 dry run's empirical size of the sup-F at 5%
    (rows with size_label "none" of dryrun/supf_grid.csv) at the series' residual AR(1) persistence
    rho and length T. Reported two ways, both mechanical: the nearest grid cell, and bilinear
    interpolation in (rho, T) inside the grid, with rho and T clamped to the grid's range (a
    clamped value is flagged). A reporting field only: it changes neither the test nor its alpha."""
    g = grid[grid.size_label == "none"]
    tab = g.pivot_table(index="rho", columns="T", values="reject05")
    rs, ts = tab.index.to_numpy(float), tab.columns.to_numpy(float)
    r = float(np.clip(rho, rs.min(), rs.max()))
    tt = float(np.clip(T, ts.min(), ts.max()))
    i_r, i_t = int(np.argmin(np.abs(rs - r))), int(np.argmin(np.abs(ts - tt)))
    j = min(np.searchsorted(rs, r, side="right"), len(rs) - 1)
    k = min(np.searchsorted(ts, tt, side="right"), len(ts) - 1)
    r0, r1 = rs[max(j - 1, 0)], rs[j]
    t0, t1 = ts[max(k - 1, 0)], ts[k]
    wr = 0.0 if r1 == r0 else (r - r0) / (r1 - r0)
    wt = 0.0 if t1 == t0 else (tt - t0) / (t1 - t0)
    v = tab.to_numpy()
    a, b = v[max(j - 1, 0)], v[j]
    lo = (1 - wt) * a[max(k - 1, 0)] + wt * a[k]
    hi = (1 - wt) * b[max(k - 1, 0)] + wt * b[k]
    return {"rho_resid": float(rho), "T": int(T), "nominal": 0.05,
            "size_nearest": float(v[i_r, i_t]), "nearest_cell": {"rho": float(rs[i_r]),
                                                                 "T": int(ts[i_t])},
            "size_interpolated": float((1 - wr) * lo + wr * hi),
            "clamped": bool(r != rho or tt != T),
            "source": "K5 dry-run grid, papers/p1_task_cost/analysis/dryrun/supf_grid.csv"}


def chow_known(series: pd.Series, date: str) -> dict:
    """Sections 6.3 and 7: Chow tests at a known month (2024-09, 2025-01). Chow tests at a known
    month: slope kink (F(1, n-3)) and intercept+slope (F(2, n-4))."""
    s = series[(series > 0) & series.notna()].sort_index()
    t, y = logt(s)
    n = len(y)
    pos = np.searchsorted(np.asarray(s.index.astype(str)), date)  # first obs at or after date
    if pos < 3 or pos > n - 3:
        return {"date": date, "in_sample": False}
    i = pos - 1
    X0 = np.column_stack([np.ones(n), t])
    s0 = _ssr_rows(y[None], X0)[0]
    Xk = np.column_stack([X0, np.clip(t - t[i], 0, None)])
    sk = _ssr_rows(y[None], Xk)[0]
    D = (np.arange(n) > i).astype(float)
    Xf = np.column_stack([X0, D, D * t])
    sf = _ssr_rows(y[None], Xf)[0]
    Fk = (s0 - sk) / (sk / (n - 3))
    Ff = ((s0 - sf) / 2) / (sf / (n - 4))
    return {"date": date, "in_sample": True, "F_kink": float(Fk),
            "p_kink": float(stats.f.sf(Fk, 1, n - 3)), "F_full": float(Ff),
            "p_full": float(stats.f.sf(Ff, 2, n - 4))}


def cusum(series: pd.Series) -> dict:
    """Section 7: OLS-residual CUSUM test of M1 (statsmodels breaks_cusumolsresid)."""
    from statsmodels.stats.diagnostic import breaks_cusumolsresid
    t, y = logt(series)
    X = np.column_stack([np.ones(len(t)), t])
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    stat, p, _ = breaks_cusumolsresid(u, ddof=2)
    return {"stat": float(stat), "p": float(p)}


# --- diagnostics (section 6.3) -------------------------------------------------------------------

# Ng-Perron (2001, Table 1) 5% critical values, GLS detrending with a linear trend (c = -13.5):
# MZa -17.3, MZt -2.91. Quoted from memory of the published table [unverified].
NG_PERRON_CV5 = {"MZa": -17.3, "MZt": -2.91}


def ng_perron(y: np.ndarray, kmax: int | None = None) -> dict:
    """Section 6.3. Ng-Perron MZa and MZt with GLS detrending (linear trend, c = -13.5) and the
    modified AIC
    lag choice."""
    n = len(y)
    kmax = kmax if kmax is not None else int(np.floor(12 * (n / 100) ** 0.25))
    kmax = max(0, min(kmax, n // 4))
    a = 1 - 13.5 / n
    z = np.column_stack([np.ones(n), np.arange(1, n + 1)])
    ya = np.r_[y[0], y[1:] - a * y[:-1]]
    za = np.vstack([z[0], z[1:] - a * z[:-1]])
    yt = y - z @ np.linalg.lstsq(za, ya, rcond=None)[0]
    dy = np.diff(yt)
    best = None
    for k in range(kmax + 1):
        rows = range(kmax, n - 1)
        Xr = np.array([[yt[t]] + [dy[t - j] for j in range(1, k + 1)] for t in rows])
        yr = dy[list(rows)]
        b = np.linalg.lstsq(Xr, yr, rcond=None)[0]
        N = len(yr)
        s2 = float(((yr - Xr @ b) ** 2).sum() / N)
        tau = b[0] ** 2 * (yt[kmax:n - 1] ** 2).sum() / s2
        maic = np.log(s2) + 2 * (tau + k) / N
        if best is None or maic < best[0]:
            best = (maic, k, b, s2)
    _, k, b, s2 = best
    s2ar = s2 / (1 - b[1:].sum()) ** 2
    ssum = (yt[:-1] ** 2).sum() / n**2
    mza = (yt[-1] ** 2 / n - s2ar) / (2 * ssum)
    msb = np.sqrt(ssum / s2ar)
    return {"MZa": float(mza), "MZt": float(mza * msb), "lags": int(k),
            "cv5": NG_PERRON_CV5}


def perron_known_break(y: np.ndarray, t: np.ndarray, i: int, lags: int = 1,
                       reps: int = 4000, seed: int = 1) -> dict:
    """Section 6.3. Perron (1989) model C ADF test with a known break after observation i (level and
    slope
    shift, one-time dummy). The 5% critical value is simulated for this n, break fraction and
    lag order under a driftless random walk (no published table needed)."""
    def tstat(yy):
        n = len(yy)
        DU = (np.arange(n) > i).astype(float)
        DT = np.clip(t - t[i], 0, None)
        DTB = (np.arange(n) == i + 1).astype(float)
        dy = np.diff(yy)
        rows = np.arange(lags + 1, n)
        X = np.column_stack([np.ones(len(rows)), t[rows], DU[rows], DT[rows], DTB[rows],
                             yy[rows - 1]] + [dy[rows - 1 - j] for j in range(1, lags + 1)])
        b, *_ = np.linalg.lstsq(X, yy[rows], rcond=None)
        u = yy[rows] - X @ b
        s2 = u @ u / (len(rows) - X.shape[1])
        V = s2 * np.linalg.pinv(X.T @ X)
        return (b[5] - 1) / np.sqrt(V[5, 5])
    stat = tstat(y)
    rng = np.random.default_rng(seed)
    sims = np.array([tstat(np.cumsum(rng.standard_normal(len(y)))) for _ in range(reps)])
    return {"t": float(stat), "cv5": float(np.quantile(sims, 0.05)),
            "p": float((1 + (sims <= stat).sum()) / (reps + 1)), "break_index": int(i)}


# Roy-Fuller (2001) bias correction as used by Perron, Shintani & Yabu (2017, Oxford Bull. Econ.
# Stat. 79:822, eq. 11; accepted manuscript read 2026-10-25), the OLS-based version of the
# correction Perron & Yabu (2009) apply. Constants from that source: a = 10; r = pd + 1 + 2n
# (estimated trend parameters: pd = 1, n = 0 here, so r = 2); truncation to 1 when
# |alpha_M - 1| <= d T^(-1/2) with d = 1. tau_pct is a percentile of the limiting distribution of
# the unit-root t-ratio under alpha = 1: tau_.50 ("median-unbiased") and tau_.85 ("upper-biased",
# the value with 85% of the mass above it), which the source tabulates only for models with
# Fourier terms. For a linear trend without them the values below were computed by simulation
# (T = 2000, 100,000 replications); the same code reproduces the source's Table 1 entry for pd = 1,
# k = 1 (-3.09, -3.83) to two decimals, and gives the Dickey-Fuller median -2.18.
RF_A = 10.0
RF_TAU = {"median_unbiased": -2.18, "upper_biased": -2.95}


def roy_fuller_C(tau: float, T: int, tau_pct: float, r: int = 2, a: float = RF_A) -> float:
    """C(tau) of PSY (2017) eq. 11 with p_T = 0 (see roy_fuller_alpha). When sqrt(c1) < a
    (T < a^2 / (1 + r), about 33 here) the source's third interval is empty and its second and
    fourth overlap on (-a, -sqrt(c1)]; the second (written first) takes precedence there. The
    choice matters only for tau below about -8, where the correction is small."""
    c1 = (1 + r) * T
    c2 = ((1 + r) * T - tau_pct**2 * (1 + T)) / (tau_pct * (a + tau_pct) * (1 + T))
    if tau > tau_pct:
        return -tau
    if tau > -a:
        return tau / T - (1 + r) / (tau + c2 * (tau + a))
    if tau > -np.sqrt(c1):
        return tau / T - (1 + r) / tau
    return 0.0


def roy_fuller_alpha(u: np.ndarray, tau_pct: float, r: int = 2, a: float = RF_A) -> dict:
    """Section 6.1 (robust trend test). Roy-Fuller bias-corrected AR(1) coefficient of the
    OLS-detrended series u (PSY 2017 eq. 11 with p_T = 0): alpha_M = alpha + C(tau) se(alpha),
    tau = (alpha - 1) / se(alpha) from OLS of u_t on u_{t-1}, and
      C = -tau                                         if tau > tau_pct
      C = tau / T - (1 + r) / (tau + c2 (tau + a))     if -a < tau <= tau_pct
      C = tau / T - (1 + r) / tau                      if -sqrt(c1) < tau <= -a
      C = 0                                            if tau <= -sqrt(c1)
    with c1 = (1 + r) T and c2 = [(1 + r) T - tau_pct^2 (1 + T)] / [tau_pct (a + tau_pct)(1 + T)]
    (C is continuous at tau_pct and at -a). Then the super-efficient alpha_MS = alpha_M if
    |alpha_M - 1| > T^(-1/2), else 1 (capped at 1)."""
    T = len(u)
    x, z = u[:-1], u[1:]
    alpha = float(x @ z / (x @ x))
    e = z - alpha * x
    se = float(np.sqrt((e @ e) / (len(z) - 1) / (x @ x)))
    tau = (alpha - 1) / se
    alpha_m = alpha + roy_fuller_C(tau, T, tau_pct, r, a) * se
    alpha_ms = 1.0 if abs(alpha_m - 1) <= T ** -0.5 else min(alpha_m, 1.0)
    return {"alpha_ols": alpha, "se": se, "tau": float(tau), "alpha_rf": float(alpha_m),
            "alpha_used": float(alpha_ms)}


def _py_fgls(t: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, float]:
    """Prais-Winsten FGLS of y on [1, t] with AR(1) coefficient alpha (first differences when
    alpha = 1); returns (slope, se) with the residual variance averaged over the residuals (PSY
    2017, omega^2 with p_T = 0)."""
    X = np.column_stack([np.ones(len(y)), t])
    if alpha >= 1.0:
        dy, dt = np.diff(y), np.diff(t)
        b = float((dt @ dy) / (dt @ dt))
        e = dy - b * dt
        return b, float(np.sqrt((e @ e) / len(e) / (dt @ dt)))
    w = np.sqrt(1 - alpha**2)
    yq = np.r_[w * y[0], y[1:] - alpha * y[:-1]]
    Xq = np.vstack([w * X[0], X[1:] - alpha * X[:-1]])
    b = np.linalg.lstsq(Xq, yq, rcond=None)[0]
    e = yq - Xq @ b
    V = (e @ e) / len(e) * np.linalg.inv(Xq.T @ Xq)
    return float(b[1]), float(np.sqrt(V[1, 1]))


def perron_yabu(series: pd.Series) -> dict:
    """Section 6.1: Perron-Yabu (2009) robust trend test with the Roy-Fuller correction as in
    Perron, Shintani & Yabu (2017): OLS detrending on [1, t]; Roy-Fuller corrected AR(1)
    coefficient of the residuals, truncated to 1 within T^(-1/2) of 1 (super-efficient);
    Prais-Winsten FGLS; normal critical values for the trend t-ratio (chi-square(1) limit of the
    Wald test under I(0) and I(1) noise). Reported: the upper-biased version (tau_.85, the
    source's recommendation) and, beside it, the median-unbiased one (tau_.50). AR(1) noise only
    (p_T = 0; no lag augmentation at T of about 21). Size on simulation in tests/estimators."""
    t, y = logt(series)
    n = len(y)
    X = np.column_stack([np.ones(n), t])
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    out = {}
    for name, tp in RF_TAU.items():
        rf = roy_fuller_alpha(u, tp)
        b, se = _py_fgls(t, y, rf["alpha_used"])
        g, seg = -12 * b, 12 * se
        out[name] = {"g": g, "se": seg, "t": g / seg, "p": float(2 * stats.norm.sf(abs(g / seg))),
                     **rf}
    return {**out["upper_biased"], "version": "upper-biased (tau_.85)",
            "median_unbiased": out["median_unbiased"]}


def unit_roots(series: pd.Series) -> dict:
    """Section 6.3. ADF and DF-GLS (arch, constant and trend, AIC lags), KPSS (constant and trend),
    Ng-Perron MZ (own code). With about 20 points non-rejection is uninformative (ES)."""
    from arch.unitroot import ADF, DFGLS, KPSS
    _t, y = logt(series)
    out = {"deterministic": "constant and linear trend", "n": len(y)}
    kmax = max(0, int(np.floor(len(y) ** (1 / 3))))
    for name, f in (("adf", lambda: ADF(y, trend="ct", max_lags=kmax, method="aic")),
                    ("dfgls", lambda: DFGLS(y, trend="ct", max_lags=kmax, method="aic")),
                    ("kpss", lambda: KPSS(y, trend="ct"))):
        try:
            r = f()
            out[name] = {"stat": float(r.stat), "p": float(r.pvalue), "lags": int(r.lags),
                         "cv5": float(r.critical_values["5%"])}
        except Exception as e:  # too few points for the lag order  # noqa: BLE001 (reported in the output, never dropped)
            out[name] = {"error": str(e)[:200]}
    try:
        out["ng_perron"] = ng_perron(y, kmax)
    except Exception as e:  # noqa: BLE001 (reported in the output, never dropped)
        out["ng_perron"] = {"error": str(e)[:200]}
    return out


def breusch_godfrey(series: pd.Series, nlags: int = 2) -> dict:
    """Section 6.3: Breusch-Godfrey LM test on the residuals of eq. (3)."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey
    t, y = logt(series)
    res = sm.OLS(y, sm.add_constant(t)).fit()
    lm, lmp, _f, _fp = acorr_breusch_godfrey(res, nlags=nlags)
    return {"lm": float(lm), "p": float(lmp), "lags": nlags}


# --- forecasts (section 8) -----------------------------------------------------------------------

def fl_A(theta: float, m: int, h: np.ndarray) -> np.ndarray:
    """Section 8 [B14]. Farmer-Lafond (2016) eq. 13: A* = -2 theta + (1 + 2 (m-1) theta / m +
    theta^2)(h + h^2/m)."""
    h = np.asarray(h, float)
    return -2 * theta + (1 + 2 * (m - 1) * theta / m + theta**2) * (h + h**2 / m)


def ma1_mle(d: np.ndarray, bounds: tuple = (-0.95, 0.95)) -> dict:
    """Section 8 (headline theta, decided 2026-10-25): exact Gaussian maximum likelihood of the
    MA(1) with mean, d_t = mu + v_t + theta v_{t-1}, on the adjacent monthly differences of ln c.
    theta is profiled (mu by GLS, sigma^2 concentrated out) over a grid and refined by a bounded
    scalar search, restricted to `bounds` (inside the invertible region; the MA(1) MLE piles up at
    |theta| = 1 in short samples). Validated against statsmodels ARIMA(0,0,1) in tests/estimators.
    Differences across a gap month are not formed (section 6.1); the differences that exist are
    treated as one sequence."""
    from scipy import optimize
    d = np.asarray(d, float)
    m = len(d)
    one = np.ones(m)

    def nll(th: float) -> float:
        Om = np.eye(m) * (1 + th**2) + np.eye(m, k=1) * th + np.eye(m, k=-1) * th
        L = np.linalg.cholesky(Om)
        z1, zd = np.linalg.solve(L, one), np.linalg.solve(L, d)
        mu = (z1 @ zd) / (z1 @ z1)
        e = zd - mu * z1
        return 0.5 * m * np.log(e @ e / m) + np.log(np.diag(L)).sum()

    grid = np.linspace(bounds[0], bounds[1], 191)
    vals = np.array([nll(x) for x in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    if hi > lo:
        r = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded",
                                     options={"xatol": 1e-6})
        th = float(r.x) if r.fun <= vals[i] else float(grid[i])
    else:
        th = float(grid[i])
    return {"theta": th, "m": m, "at_bound": bool(min(abs(th - bounds[0]),
                                                      abs(th - bounds[1])) < 1e-3)}


def resolve_theta(series_or_d, setting, bounds=(-0.95, 0.95)) -> dict:
    """Section 8: one theta setting made concrete. setting == 'estimated': ma1_mle on the
    series' own monthly differences (inside bounds); a number: that fixed value."""
    if setting != "estimated":
        return {"theta": float(setting), "source": "fixed"}
    if isinstance(series_or_d, pd.Series):
        t, y = logt(series_or_d)
        _, d = adjacent_diffs(t, y)
    else:
        d = np.asarray(series_or_d, float)
    return {**ma1_mle(d, tuple(bounds)), "source": "estimated (MA(1) MLE)"}


def fl_theta(series_or_d, fc: dict) -> dict:
    """Section 8: the headline theta, fc['fl_theta'] (D11: fixed at Farmer-Lafond's 0.63;
    'estimated' is also accepted)."""
    return resolve_theta(series_or_d, fc["fl_theta"], fc.get("fl_theta_bounds", (-0.95, 0.95)))


def theta_sensitivity(series_or_d, fc: dict) -> dict:
    """Section 8: the sensitivity theta settings (D11: estimated, 0.25), keyed by their label
    ('estimated' or the number as written in the config)."""
    b = fc.get("fl_theta_bounds", (-0.95, 0.95))
    return {str(x): resolve_theta(series_or_d, x, b) for x in fc.get("fl_theta_sensitivity", [])}


def fl_forecast(series: pd.Series, horizons, theta: float, quantiles, lead: int = 0) -> dict:
    """Section 8 [B14; theta D11]. Farmer-Lafond forecast: mu and K from the m
    adjacent differences (mu with theta = 0, as Farmer-Lafond do), median ln c at H = lead + h
    months after the last observed month = ln c_T + mu H, quantiles from
    (E / (K sqrt(A*(H)/(1+theta^2)))) ~ t(m-1) (their eqs. 15-16). h counts months after the
    forecast origin, the C1 data cut-off; lead is the number of months from the last observed
    month to the cut-off (0 if the series ends at the cut-off)."""
    t, y = logt(series)
    _, d = adjacent_diffs(t, y)
    m = len(d)
    mu, K = d.mean(), d.std(ddof=1)
    h = np.asarray(list(horizons), float)
    H = h + lead
    scale = K * np.sqrt(fl_A(theta, m, H) / (1 + theta**2))
    q = {f"q{round(p * 100):02d}": (y[-1] + mu * H + stats.t.ppf(p, m - 1) * scale).tolist()
         for p in quantiles}
    return {"horizons": h.astype(int).tolist(), "lead_from_last_obs": int(lead),
            "theta": theta, "m": m, "mu": float(mu),
            "K": float(K), "ln_c_last": float(y[-1]), "scale": scale.tolist(), "ln_quantiles": q,
            "g_implied": float(-12 * mu)}


def fl_draws(t: np.ndarray, y: np.ndarray, h: np.ndarray, theta: float, n: int,
             rng: np.random.Generator) -> np.ndarray:
    """Section 8, M4 in the mixture. Draws from the Farmer-Lafond predictive distribution of ln
    c_{T+h} (n x len(h))."""
    _, d = adjacent_diffs(t, y)
    m = len(d)
    scale = d.std(ddof=1) * np.sqrt(fl_A(theta, m, h) / (1 + theta**2))
    return y[-1] + d.mean() * h + rng.standard_t(m - 1, (n, 1)) * scale


def nw_beta_cov(t: np.ndarray, y: np.ndarray, cfg_inf: dict) -> tuple:
    """Section 8: OLS of y on (1, t) with its Newey-West covariance (Bartlett, S = 1.3 sqrt(n)),
    the covariance from which M1 and M3 draw their coefficients. Returns (beta, V, residuals)."""
    X = np.column_stack([np.ones(len(t)), t])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    nobs = len(y)
    S = cfg_inf.get("nw_bandwidth_coef", 1.3) * np.sqrt(nobs)
    A = np.linalg.solve(X.T @ X, X.T)
    zs = [A[0] * u, A[1] * u]
    lrv = [bartlett_lrv(z, S)[0] for z in zs]
    cov = 0.5 * (bartlett_lrv(zs[0] + zs[1], S)[0] - lrv[0] - lrv[1])
    V = nobs * np.array([[lrv[0], cov], [cov, lrv[1]]])
    V = V + 1e-12 * np.eye(2)
    return beta, V, u


def segment_rates(t: np.ndarray, y: np.ndarray, break_t: float, cfg_inf: dict,
                  levels=(0.90, 0.95)) -> dict:
    """Section 2a, K4 (author decision 2026-10-26): the M3 rates before and after the break with
    intervals from the Newey-West covariance of each segment's OLS, the covariance m3_draws
    already uses for the post-break segment (normal critical values, as its draws). Conditional
    on the estimated break date: the break-date uncertainty is not included. Segments share the
    break month; a segment with fewer than 5 months gets no rate (as m3_draws)."""
    out = {"conditional_on_break_date": True}
    for lab, keep in (("before", t <= break_t), ("after", t >= break_t)):
        if keep.sum() < 5:
            out[lab] = {"n": int(keep.sum()), "g": np.nan}
            continue
        beta, V, _ = nw_beta_cov(t[keep], y[keep], cfg_inf)
        g, se = -12.0 * beta[1], 12.0 * float(np.sqrt(V[1, 1]))
        row = {"n": int(keep.sum()), "g": float(g), "se": se}
        for lv in levels:
            z = stats.norm.ppf(0.5 + lv / 2)
            row[f"ci{round(lv * 100)}"] = (g - z * se, g + z * se)
        out[lab] = row
    return out


def m1_draws(t: np.ndarray, y: np.ndarray, h: np.ndarray, n: int, rng: np.random.Generator,
             cfg_inf: dict) -> np.ndarray:
    """Section 8, M1 in the mixture. M1 predictive draws by parametric bootstrap: (a, b) from
    N(beta_hat, V_NW) plus an AR(1)
    error continued from the last residual (innovation variance from the residuals)."""
    beta, V, u = nw_beta_cov(t, y, cfg_inf)
    rho = float(np.clip(np.dot(u[1:], u[:-1]) / max(np.dot(u[:-1], u[:-1]), 1e-12), -0.99, 0.99))
    sig = np.std(u[1:] - rho * u[:-1], ddof=1)
    coefs = rng.multivariate_normal(beta, V, n)
    tf = t[-1] + h
    out = coefs[:, :1] + coefs[:, 1:] * tf
    hmax = int(h.max())
    e = rng.standard_normal((n, hmax)) * sig
    ar = np.empty((n, hmax))
    prev = np.full(n, u[-1])
    for k in range(hmax):
        prev = rho * prev + e[:, k]
        ar[:, k] = prev
    return out + ar[:, h.astype(int) - 1]


def m3_draws(t: np.ndarray, y: np.ndarray, h: np.ndarray, break_t: float, n: int,
             rng: np.random.Generator, cfg_inf: dict) -> np.ndarray:
    """Section 8, M3 in the mixture. M3: the post-break slope extrapolated; M1 machinery applied to
    the post-break segment
    (level continuous at the break)."""
    keep = t >= break_t
    return m1_draws(t[keep], y[keep], h, n, rng, cfg_inf) if keep.sum() >= 5 else None


def quad_scenario(t: np.ndarray, y: np.ndarray, h: np.ndarray) -> list:
    """Section 8. M2 as a scenario only (never in the mixture): the fitted quadratic
    extrapolated."""
    b = np.polyfit(t, y, 2)
    return np.polyval(b, t[-1] + h).tolist()


def summarize_draws(D: np.ndarray, quantiles) -> dict:
    """Section 8: quantiles of predictive draws (ln c), by horizon."""
    return {f"q{round(p * 100):02d}": np.quantile(D, p, axis=0).tolist() for p in quantiles}


def interval_hit(draws_or_q, actual: np.ndarray, level: float) -> np.ndarray:
    """Section 8: whether the actual value lies in the central `level` interval of the draws."""
    lo, hi = np.quantile(draws_or_q, [0.5 - level / 2, 0.5 + level / 2], axis=0)
    return (lo <= actual) & (actual <= hi)


def rolling_origin(series: pd.Series, cfg: dict, rng: np.random.Generator,
                   use_m3_break: bool = False, n_draws: int = 1000,
                   theta_sens: bool = False) -> pd.DataFrame:
    """Section 8, pseudo-out-of-sample evaluation. Pseudo-out-of-sample: fit on the first m
    observations (m = 12 .. T-1), forecast every
    held-out month. Rows: origin, horizon (months), model, error (actual - median), hit50/80/90.
    Models: M1, M4 (Farmer-Lafond, theta as the headline, fixed at 0.63 by D11), M3 (only if
    use_m3_break: the sup-F on the full series rejected; the break date is re-estimated on each
    window by the kink sup-F), and the equal-weight mixture of these. With theta_sens, also
    "M4[theta=<label>]" for each sensitivity setting (an estimated theta is re-estimated on each
    window); these are not in the mixture."""
    t, y = logt(series)
    T = len(y)
    fc = cfg["forecast"]
    inf = cfg["inference"]
    levels = fc["coverage_levels"]
    rows = []
    for m in range(fc["rolling_min_window"], T):
        tt, yy = t[:m], y[:m]
        h = t[m:] - tt[-1]
        actual = y[m:]
        dd = adjacent_diffs(tt, yy)[1]
        th = fl_theta(dd, fc)["theta"]
        draws = {"M1": m1_draws(tt, yy, h, n_draws, rng, inf),
                 "M4": fl_draws(tt, yy, h, th, n_draws, rng)}
        if use_m3_break and m >= 10:
            F = supf_stats(tt, yy, inf["trimming"])[0]
            i = list(break_grid(m, inf["trimming"]))[int(np.argmax(F))]
            d3 = m3_draws(tt, yy, h, tt[i], n_draws, rng, inf)
            if d3 is not None:
                draws["M3"] = d3
        draws["mixture"] = np.vstack(list(draws.values()))
        if theta_sens:   # M4 under each sensitivity theta; outside the mixture
            for lab, ts in theta_sensitivity(dd, fc).items():
                draws[f"M4[theta={lab}]"] = fl_draws(tt, yy, h, ts["theta"], n_draws, rng)
        for name, D in draws.items():
            med = np.median(D, axis=0)
            hits = {f"hit{int(lv * 100)}": interval_hit(D, actual, lv) for lv in levels}
            for k in range(len(h)):
                rows.append({"origin": m, "horizon": int(h[k]), "model": name,
                             "error": float(actual[k] - med[k]),
                             **{key: bool(v[k]) for key, v in hits.items()}})
    return pd.DataFrame(rows)


def rolling_summary(r: pd.DataFrame) -> list[dict]:
    """Section 8: mean error, MAE and interval coverage by model and horizon."""
    if r.empty:
        return []
    g = r.groupby(["model", "horizon"])
    s = g.agg(n=("error", "size"), mean_error=("error", "mean"),
              mae=("error", lambda e: np.abs(e).mean()),
              **{c: (c, "mean") for c in r.columns if c.startswith("hit")})
    return s.reset_index().to_dict("records")


# --- historical comparison (section 10, C1-C6) ---------------------------------------------------

def nhgri_windows(cost: pd.Series, cpi: pd.Series | None, years: float) -> dict:
    """Section 10, group B (C2, C3). Fastest log-linear decline over all windows of the given length
    (years), by regression of
    ln cost on time in years over the observations inside each window (C3); real (CPI-U) and
    nominal. cost and cpi are indexed by Timestamp."""
    out = {}
    for label, c in (("nominal", cost), ("real", None if cpi is None else cost / _cpi_at(cpi, cost.index))):
        if c is None:
            continue
        c = c.dropna().sort_index()
        tyears = (c.index - c.index[0]).days.to_numpy() / 365.25
        y = np.log(c.to_numpy(float))
        best, rates = None, []
        for i in range(len(c)):
            inside = (tyears >= tyears[i]) & (tyears <= tyears[i] + years + 1e-9)
            if tyears[i] + years > tyears[-1] + 1e-9 or inside.sum() < 3:
                continue
            g = -np.polyfit(tyears[inside], y[inside], 1)[0]
            rates.append((str(c.index[i].date()), g))
            if best is None or g > best[1]:
                best = (str(c.index[i].date()), g)
        out[label] = {"fastest_g": None if best is None else float(best[1]),
                      "start": None if best is None else best[0], "windows": len(rates),
                      "long_run_g": float(-np.polyfit(tyears, y, 1)[0])}
    return out


def _cpi_at(cpi: pd.Series, idx: pd.DatetimeIndex) -> np.ndarray:
    m = cpi.copy()
    m.index = m.index.to_period("M")
    return m.reindex(idx.to_period("M")).to_numpy(float)


def historical_benchmarks(hist: dict) -> dict:
    """Section 10, group A (C4). g_max (largest group A fastest-window rate) and g_med (median
    across group A technologies of
    each technology's fastest published window), from the config table."""
    A = {k: max(w["g"] for w in v["windows"]) for k, v in hist["group_A"].items()}
    return {"by_technology": A, "g_max": float(max(A.values())),
            "g_med": float(np.median(list(A.values())))}


def historical_long_run(hist: dict, nhgri_data=None) -> dict:
    """Section 10 (C3): each benchmark technology's long-run average rate, reported beside the
    fastest-window comparison and never tested. Groups A and C from the config table; group B
    (NHGRI) as the log-linear slope over the whole series, nominal and real."""
    out = {grp: {k: v["long_run"] for k, v in hist[grp].items()}
           for grp in ("group_A", "group_C")}
    if nhgri_data is not None:
        nh = nhgri_windows(nhgri_data[0], nhgri_data[1], 1.0)
        out["group_B"] = {"nhgri_genome": {lab: {"g": v["long_run_g"]} for lab, v in nh.items()}}
    out["note"] = "long-run averages are reported, not tested (section 10, C3)"
    return out


def compare_history(ci: tuple, est: float, g_max: float, g_med: float,
                    ci95: tuple | None = None) -> dict:
    """Section 10 / H3 (C4). C4: faster than any benchmark if the lower bound > g_max; slower than
    the typical fast
    episode if the upper bound < g_med; otherwise within the historical range. Reporting (section
    2a): g_AI / g_max with its 90% (and, if ci95 is given, 95%) interval; the label uses the 90%
    interval only."""
    if not np.isfinite(ci[0]):
        v = "inconclusive"
    elif ci[0] > g_max:
        v = "faster than any benchmark"
    elif ci[1] < g_med:
        v = "slower than the typical fast episode"
    else:
        v = "within the historical range"
    out = {"verdict": v, "g": est, "ci": ci, "ratio_to_gmax": est / g_max if g_max else np.nan}
    if g_max:
        out["ratio_to_gmax_ci90"] = (ci[0] / g_max, ci[1] / g_max)
        if ci95 is not None:
            out["ci95"] = ci95
            out["ratio_to_gmax_ci95"] = (ci95[0] / g_max, ci95[1] / g_max)
    return out


def stage_of_life(hist: dict, years: int) -> dict:
    """Section 10, stage of life (C5). C5: benchmark windows starting within `years` of commercial
    sale (start year parsed from
    the period label)."""
    out = {}
    for k, v in hist["group_A"].items():
        if v.get("start") is None:   # no verified start date: excluded by author decision (C5)
            out[k] = None
            continue
        rates = [w["g"] for w in v["windows"]
                 if (y0 := _start_year(w["period"])) is not None and v["start"] <= y0 <= v["start"] + years]
        out[k] = max(rates) if rates else None
    vals = [x for x in out.values() if x is not None]
    return {"by_technology": out, "g_max": max(vals) if vals else None,
            "g_med": float(np.median(vals)) if vals else None}


def _start_year(period: str) -> int | None:
    import re
    m = re.match(r"\s*(\d{4})", period)
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    warm()
