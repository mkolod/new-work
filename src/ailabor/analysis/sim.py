"""Paper 2 dry-run simulation (preregistration/p2_new_work.md, section 13): SIMULATED layouts and
outcomes only.

No Paper 2 file has been downloaded or opened and the layout check (section 0.1 step 2) has not
been done, so every layout here is simulated: the occupation list, the write-in counts per
occupation and sample, the crosswalk from 2002 to 2018 Census codes, the O*NET update structure,
the OEWS consistent occupations and the QCEW series. Where section 13 asks for "the real layout",
this module stands in for it and says so; the dry run is repeated on the real layout after the
layout check. Every noise scale below is an assumption that only sets the noise level.

Moments taken from the preregistration (section 0.2, exposure side, not outcomes): task-level
human beta mean 0.30, occupation-level sd 0.21, share E1 or E2 0.47 (the latent model below
reproduces these and gives a within-occupation sd of 0.284 against 0.30); the software members'
May 2021 employment (152,610; 1,364,180; 190,120) and exposure percentiles (97th, 93rd, 72nd).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ailabor.analysis import p2_estimators as est

DELTA_H1 = float(np.log(1.25))

# --------------------------------------------------------------------------- H1 / H3 layout


@dataclass
class H1Layout:
    occ: pd.DataFrame          # occ, major, emp21, E, S, DS, RS, a (log rate effect), code02
    n: dict                    # sample year -> write-in counts aligned with occ
    xwalk: pd.DataFrame        # code02, occ, share (2019 employment shares)
    base_rate: float
    size: str
    donors_major: str = "15"
    meta: dict = field(default_factory=dict)


def h1_layout(seed: int = 2, size: str = "large", n_occ: int = 530) -> H1Layout:
    """Simulated stand-in for the real occupation list and write-in counts. size "large": about
    2,000 new titles per sample (section 12's larger assumption); "small": about 500.
    Write-ins: 40,000 per sample in 2019 and 2024 and 30,000 in 2009 (assumption: the files'
    sizes are not known before the layout check), allocated across occupations in proportion to
    employment^0.9 with lognormal noise (sd 0.5), at least 5 per occupation."""
    rng = np.random.default_rng([seed, 0 if size == "large" else 1])
    others = [f"{m:02d}" for m in range(11, 55, 2) if m != 15][:22]
    major = np.concatenate([np.repeat("15", 20), rng.choice(others, n_occ - 20)])
    occ = pd.DataFrame({"occ": [f"o{i:04d}" for i in range(n_occ)], "major": major})
    occ["emp21"] = np.exp(rng.normal(10.6, 1.3, n_occ))
    mg = {m: rng.normal(0, 0.6) for m in np.unique(major)}
    mg["15"] = 0.9
    raw = np.array([mg[m] for m in major]) + rng.normal(0, 0.8, n_occ)
    occ["E"] = est.standardise(raw, occ.emp21)
    # software (three codes), data scientists, research scientists in major group 15
    sw = np.flatnonzero(major == "15")[:5]
    occ["S"] = 0.0
    occ["DS"] = 0.0
    occ["RS"] = 0.0
    occ.loc[sw[:3], "S"] = 1.0
    occ.loc[sw[3], "DS"] = 1.0
    occ.loc[sw[4], "RS"] = 1.0
    zq = stats.norm.ppf([0.97, 0.93, 0.72, 0.92, 0.80])
    occ.loc[sw, "E"] = zq
    occ.loc[sw[:3], "emp21"] = [152_610, 1_364_180, 190_120]
    occ.loc[sw[3], "emp21"] = 105_980
    occ.loc[sw[4], "emp21"] = 30_840
    occ["E"] = est.standardise(occ.E, occ.emp21)
    # write-ins
    n = {}
    for t, tot in ((2009, 30_000), (2019, 40_000), (2024, 40_000)):
        w = occ.emp21.to_numpy() ** 0.9 * np.exp(rng.normal(0, 0.5, n_occ))
        n[t] = 5 + rng.multinomial(tot - 5 * n_occ, w / w.sum())
    # occupation log-rate effects (sd 0.8), software set so that the group has about 40 (large) or
    # 10 (small) new titles per sample
    a = rng.normal(0, 0.8, n_occ)
    target = 2000 if size == "large" else 500
    base = target / np.sum(n[2019] * np.exp(a))
    soft_n = n[2019][sw[:3]].sum()
    want = 40 if size == "large" else 10
    a[sw[:3]] = np.log(want / (base * soft_n))
    occ["a"] = a
    # 2002 codes: 90% one-to-one, 10% of 2002 codes split into 2-3 2018 codes (many-to-many
    # allocation by 2019 employment shares; assumption)
    code02 = []
    i = 0
    c = 0
    while i < n_occ:
        k = 1 if rng.uniform() < 0.9 else int(rng.integers(2, 4))
        code02 += [f"c{c:04d}"] * min(k, n_occ - i)
        i += k
        c += 1
    occ["code02"] = code02[:n_occ]
    xw = occ[["code02", "occ"]].copy()
    w19 = occ.emp21 * np.exp(rng.normal(0, 0.1, n_occ))
    xw["share"] = w19 / w19.groupby(occ.code02).transform("sum")
    return H1Layout(occ=occ, n=n, xwalk=xw, base_rate=float(base), size=size,
                    meta={"seed": seed, "n_occ": n_occ, "new_titles_target": target,
                          "software_new_target": want})


def nb_counts(mu: np.ndarray, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Counts with mean mu and variance phi x mu (gamma-Poisson mixture; Poisson when phi = 1)."""
    if phi <= 1.0 + 1e-12:
        return rng.poisson(mu)
    shape = mu / (phi - 1.0)
    g = rng.gamma(shape, 1.0 / np.maximum(shape, 1e-300))
    return rng.poisson(mu * g)


def h1_outcome(lay: H1Layout, beta1: float, beta3: float, phi: float, rng: np.random.Generator,
               beta_pre: float = 0.0, tau24: float = 0.0, tau09: float = 0.0) -> dict:
    """One draw of k_{o,t} for 2009 (on 2018 codes, then summed to 2002 codes as the file would
    show them), 2019 and 2024. beta_pre: the 2009 -> 2019 gradient (planted 0 in the dry run)."""
    o = lay.occ
    E, S = o.E.to_numpy(), o.S.to_numpy()
    r = lay.base_rate * np.exp(o.a.to_numpy())
    mu19 = lay.n[2019] * r
    mu24 = lay.n[2024] * r * np.exp(tau24 + beta1 * E + beta3 * S)
    mu09 = lay.n[2009] * r * np.exp(tau09 - beta_pre * E)
    k19 = np.minimum(nb_counts(mu19, phi, rng), lay.n[2019])
    k24 = np.minimum(nb_counts(mu24, phi, rng), lay.n[2024])
    k09 = np.minimum(nb_counts(mu09, phi, rng), lay.n[2009])
    c09 = pd.DataFrame({"code02": o.code02, "k": k09, "n": lay.n[2009]}).groupby(
        "code02", as_index=False).sum()
    return {"k19": k19, "k24": k24, "c09": c09}


def h1_wide(lay: H1Layout, k0, n0, k1, n1, occ_index=None) -> pd.DataFrame:
    o = lay.occ.set_index("occ")
    idx = o.index if occ_index is None else occ_index
    w = pd.DataFrame({"k0": k0, "n0": n0, "k1": k1, "n1": n1}, index=idx)
    return w.join(o[["E", "S", "DS", "RS", "major"]])


def h1_long(lay: H1Layout, out: dict) -> pd.DataFrame:
    """Long occupation x sample data (2019, 2024) for pyfixest fepois."""
    o = lay.occ
    a = o.assign(t=2019, k=out["k19"], n=lay.n[2019])
    b = o.assign(t=2024, k=out["k24"], n=lay.n[2024])
    return pd.concat([a, b], ignore_index=True)


# --------------------------------------------------------------------------- H2 layout

SIG_G, C1, C2 = 0.9036, 0.1014, 1.5181   # latent model calibrated to section 0.2's moments
FLAG_SHIFT = 1.0                          # flagged (AI-mention) new statements: latent + 1.0
ETA_SD = 0.3                              # occupation-specific gap heterogeneity (latent scale)
FLAG_NEW, FLAG_COMP = 0.20, 0.02          # shares flagged (assumption)


def _exp_score(mu: np.ndarray, var: float) -> np.ndarray:
    s = np.sqrt(var)
    p0 = stats.norm.cdf((C1 - mu) / s)
    p2 = 1 - stats.norm.cdf((C2 - mu) / s)
    return 0.5 * (1 - p0 - p2) + p2


@dataclass
class H2Layout:
    gamma: np.ndarray        # occupation latent means
    occ_new: np.ndarray      # occupation of each new statement
    flag_new: np.ndarray
    occ_comp: np.ndarray     # occupation of each comparator
    pair: np.ndarray         # index of the new statement each comparator belongs to
    flag_comp: np.ndarray
    n_new_primary: int
    marg: np.ndarray         # marginal label distribution used for rater replacement


def h2_layout(n_new_primary: int, seed: int = 3) -> H2Layout:
    """Simulated post-window update structure: about n_new_primary / 0.8 incumbent new statements
    (20% carry the AI-mention flag) in occupations with 1 + Poisson(1.5) new statements each, two
    comparators per new statement (2% flagged)."""
    rng = np.random.default_rng([seed, n_new_primary])
    n_all = round(n_new_primary / (1 - FLAG_NEW))
    counts = []
    while sum(counts) < n_all:
        counts.append(1 + rng.poisson(1.5))
    counts[-1] -= sum(counts) - n_all
    counts = [c for c in counts if c > 0]
    G = len(counts)
    gamma = rng.normal(0, SIG_G, G)
    occ_new = np.repeat(np.arange(G), counts)
    flag_new = np.zeros(n_all, bool)
    flag_new[rng.choice(n_all, round(FLAG_NEW * n_all), replace=False)] = True
    pair = np.repeat(np.arange(n_all), 2)
    occ_comp = occ_new[pair]
    flag_comp = rng.uniform(size=len(pair)) < FLAG_COMP
    # population marginal of true labels (existing tasks), for the rater's replacement draws
    g = gamma[occ_comp]
    p0 = stats.norm.cdf(C1 - g).mean()
    p2 = (1 - stats.norm.cdf(C2 - g)).mean()
    marg = np.array([p0, 1 - p0 - p2, p2])
    return H2Layout(gamma, occ_new, flag_new, occ_comp, pair, flag_comp,
                    int((~flag_new).sum()), marg)


def _ols_weights(lay: H2Layout, primary: bool) -> tuple[np.ndarray, np.ndarray]:
    """Expected within-OLS weights by occupation, m c / (m + c), for the primary (flagged dropped)
    or all-statement sample."""
    G = len(lay.gamma)
    if primary:
        keep_new = ~lay.flag_new
        keep_comp = keep_new[lay.pair] & ~lay.flag_comp
    else:
        keep_new = np.ones_like(lay.flag_new)
        keep_comp = np.ones_like(lay.flag_comp)
    m = np.bincount(lay.occ_new[keep_new], minlength=G).astype(float)
    c = np.bincount(lay.occ_comp[keep_comp], minlength=G).astype(float)
    w = np.where((m > 0) & (c > 0), m * c / np.maximum(m + c, 1), 0.0)
    return w, m


def h2_truth(lay: H2Layout, shift: float, primary: bool = True) -> float:
    """True-label theta (within-occupation, OLS-weighted) for a latent shift of new statements,
    integrating the occupation heterogeneity eta ~ N(0, ETA_SD^2)."""
    w, _ = _ols_weights(lay, primary)
    G = len(lay.gamma)
    base = _exp_score(lay.gamma, 1.0)
    new_unf = _exp_score(lay.gamma + shift, 1.0 + ETA_SD ** 2)
    if primary:
        gap = new_unf - base
    else:
        nf = np.bincount(lay.occ_new[lay.flag_new], minlength=G)
        nu = np.bincount(lay.occ_new[~lay.flag_new], minlength=G)
        new_f = _exp_score(lay.gamma + shift + FLAG_SHIFT, 1.0 + ETA_SD ** 2)
        tot = np.maximum(nf + nu, 1)
        gap = (nu * new_unf + nf * new_f) / tot - base
    return float(np.sum(w * gap) / np.sum(w))


def h2_shift_for(lay: H2Layout, theta_true: float) -> float:
    """Latent shift giving the target true-label theta in the primary sample (bisection)."""
    return float(optimize.brentq(lambda s: h2_truth(lay, s, True) - theta_true, -6, 6,
                                 xtol=1e-12))


def h2_outcome(lay: H2Layout, shift: float, accuracy: float, rng: np.random.Generator) -> dict:
    """One draw: true labels for new statements (latent gamma + shift + eta_o + flag shift + e) and
    comparators (gamma + e); the rater keeps the true label with probability `accuracy` (kappa
    in expectation) and otherwise draws from the population marginal, so the rated theta is
    accuracy x the true-label theta."""
    G = len(lay.gamma)
    eta = rng.normal(0, ETA_SD, G)
    u_new = (lay.gamma[lay.occ_new] + shift + eta[lay.occ_new] + FLAG_SHIFT * lay.flag_new
             + rng.standard_normal(len(lay.occ_new)))
    u_comp = lay.gamma[lay.occ_comp] + rng.standard_normal(len(lay.occ_comp))
    cat = lambda u: np.where(u < C1, 0, np.where(u < C2, 1, 2))
    t_new, t_comp = cat(u_new), cat(u_comp)
    def rate(t):
        keep = rng.uniform(size=len(t)) < accuracy
        rep = rng.choice(3, size=len(t), p=lay.marg)
        return np.where(keep, t, rep)
    r_new, r_comp = rate(t_new), rate(t_comp)
    score = np.array([0.0, 0.5, 1.0])
    return {"x_new": score[r_new], "x_comp": score[r_comp], "true_new": t_new,
            "true_comp": t_comp, "rated_new": r_new, "rated_comp": r_comp}


def h2_arrays(lay: H2Layout, out: dict, primary: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if primary:
        kn = ~lay.flag_new
        kc = kn[lay.pair] & ~lay.flag_comp
    else:
        kn = np.ones_like(lay.flag_new)
        kc = np.ones_like(lay.flag_comp)
    y = np.concatenate([out["x_new"][kn], out["x_comp"][kc]])
    new = np.concatenate([np.ones(kn.sum()), np.zeros(kc.sum())])
    occ = np.concatenate([lay.occ_new[kn], lay.occ_comp[kc]])
    return y, new, occ


# --------------------------------------------------------------------------- H4 layout


@dataclass
class H4Layout:
    df: pd.DataFrame          # index occ: emp13, emp19, emp25, emp21, wage13/19/25, E, sd_e, sd_w
    group: list
    exclude: list
    cpi: dict
    meta: dict


def h4_layout(seed: int = 4, n_occ: int = 420, sd_emp: float = 0.10, sd_wage: float = 0.05
              ) -> H4Layout:
    """Simulated consistent OEWS occupations (2013, 2019, 2025 levels built from simulated long
    differences). Employment lognormal (median about 120,000); the software group's three members
    at their May 2021 sizes (section 0.2); occupation residual sd proportional to emp^-0.25,
    scaled so that the median random donor triple's residual sd equals sd_emp (employment) or
    sd_wage (wage), section 12's guesses (0.10-0.20; wages less dispersed)."""
    rng = np.random.default_rng([seed, int(sd_emp * 1000), int(sd_wage * 1000)])
    occ = [f"h{i:04d}" for i in range(n_occ)]
    emp19 = np.exp(rng.normal(11.7, 1.2, n_occ))
    raw = rng.normal(0, 1, n_occ)
    grp = occ[:3]
    others_excl = occ[3:5]                 # data scientists, research scientists (own beta)
    emp19[:5] = [152_610, 1_364_180, 190_120, 105_980, 30_840]
    raw[:5] = stats.norm.ppf([0.97, 0.93, 0.72, 0.92, 0.80]) * 1.0
    emp21 = emp19 * np.exp(rng.normal(0, 0.03, n_occ))
    E = est.standardise(raw, emp21)
    wage19 = np.exp(rng.normal(np.log(58_000), 0.45, n_occ))
    wage19[:3] = [116_000, 118_000, 101_000]
    rel = (np.median(emp19) / emp19) ** 0.25
    df = pd.DataFrame({"emp19": emp19, "emp21": emp21, "E": E, "wage19": wage19, "rel": rel},
                      index=occ)
    # scale residual sds to the median donor-triple target
    don = df.index[(df.emp19 >= 50_000) & ~df.index.isin(occ[:5])]
    trip = [rng.choice(don, 3, replace=False) for _ in range(2000)]
    def trip_sd(sd_occ):
        v = []
        for t in trip:
            s = df.loc[t, "emp19"] / df.loc[t, "emp19"].sum()
            v.append(np.sqrt(np.sum((s * sd_occ * df.loc[t, "rel"]) ** 2)))
        return np.median(v)
    k_e = sd_emp / trip_sd(1.0)
    k_w = sd_wage / trip_sd(1.0)
    df["sd_e"] = k_e * df.rel
    df["sd_w"] = k_w * df.rel
    df["dlag_e"] = rng.normal(0.04, 2 * sd_emp, n_occ)
    df["dlag_w"] = rng.normal(0.03, 2 * sd_wage, n_occ)
    cpi = {"07": 1.0, "13": 1.13, "19": 1.23, "25": 1.48}
    return H4Layout(df, grp, [*grp, *others_excl], cpi,
                    {"seed": seed, "sd_emp": sd_emp, "sd_wage": sd_wage, "k_e": k_e, "k_w": k_w})


H4_COEF = {"a": 0.02, "b": -0.01, "c": 0.3}


def h4_outcome(lay: H4Layout, outcome: str, beta4: float, rng: np.random.Generator
               ) -> pd.DataFrame:
    """One draw of the levels: dy(19 -> 25) = a + b E + c dy_lag + e (+ beta4 for the group's
    members, so the aggregate's log change shifts by beta4 exactly). Wages are real changes,
    stored nominal with the cpi."""
    d = lay.df.copy()
    sd = d.sd_e if outcome == "emp" else d.sd_w
    lag = d.dlag_e if outcome == "emp" else d.dlag_w
    dy = (H4_COEF["a"] + H4_COEF["b"] * d.E + H4_COEF["c"] * lag
          + rng.normal(0, 1, len(d)) * sd)
    dy[d.index.isin(lay.group)] += beta4
    if outcome == "emp":
        d["emp13"] = d.emp19 * np.exp(-lag)
        d["emp25"] = d.emp19 * np.exp(dy)
        d["wage13"] = d.wage19
        d["wage25"] = d.wage19
    else:
        d["emp13"] = d.emp19
        d["emp25"] = d.emp19
        c = lay.cpi
        d["wage13"] = d.wage19 * np.exp(-lag) * c["13"] / c["19"]
        d["wage25"] = d.wage19 * np.exp(dy) * c["25"] / c["19"]
    return d[["emp13", "emp19", "emp25", "emp21", "wage13", "wage19", "wage25", "E"]]


def h4_aggregation_term(lay: H4Layout, outcome: str, nodes: int = 40,
                        group: list | None = None) -> dict:
    """The aggregation (Jensen) term J_g of the H4 estimand (DESIGN.md section 10.4; author decision
    2026-11-01, 2c). With members i of the group following dy_i = m_i + beta4 + sd_i z_i,
    m_i = a + b E_i + c lag_i, the aggregated unit's change is log sum_i s_i exp(dy_i) (s_i: May
    2019 employment shares for "emp", May 2019 wage-bill shares for "wage"), its lag
    -log sum_i s_i exp(-lag_i) and its exposure the May 2021 employment-weighted mean, so
    E[beta4_hat] = beta4 + J_g with
        J_g = E log sum_i s_i exp(m_i + sd_i z_i) - (a + b E_g + c lag_g).
    The expectation is by Gauss-Hermite quadrature (`nodes` per member; deterministic). Returns
    J and its noise and heterogeneity parts."""
    import itertools
    g = list(lay.group if group is None else group)
    d = lay.df.loc[g]
    lag = (d.dlag_e if outcome == "emp" else d.dlag_w).to_numpy(float)
    sd = (d.sd_e if outcome == "emp" else d.sd_w).to_numpy(float)
    wt = d.emp19.to_numpy(float) if outcome == "emp" else (d.emp19 * d.wage19).to_numpy(float)
    s = wt / wt.sum()
    E = d.E.to_numpy(float)
    Eg = float(np.average(E, weights=d.emp21.to_numpy(float)))
    C = H4_COEF
    m = C["a"] + C["b"] * E + C["c"] * lag
    lag_g = float(-np.log(np.sum(s * np.exp(-lag))))
    pred = C["a"] + C["b"] * Eg + C["c"] * lag_g
    x, wq = np.polynomial.hermite_e.hermegauss(nodes)
    wq = wq / wq.sum()
    Z = np.array(list(itertools.product(x, repeat=len(g))))
    W = np.prod(np.array(list(itertools.product(wq, repeat=len(g)))), axis=1)
    e_agg = float(W @ np.log(np.exp(m[None] + Z * sd[None]) @ s))
    mean_agg = float(np.log(np.exp(m) @ s))
    return {"J": e_agg - pred, "noise": e_agg - mean_agg, "heterogeneity": mean_agg - pred,
            "shares": s.tolist(), "lag_members": lag.tolist(), "sd_members": sd.tolist(),
            "lag_g": lag_g, "E_g": Eg}


# --------------------------------------------------------------------------- S5


def s5_series(dgp: str, brk: float, rng: np.random.Generator, end: str = "2026Q2") -> pd.Series:
    """Quarterly log employment 2010Q1-end. "ts": trend 0.005 a quarter + quarter effects + AR(1)
    (rho 0.7, innovation sd 0.006) + a transitory COVID dip (2020Q2-2021Q4, -0.05 decaying);
    "rw": random walk with drift 0.005, quarter effects in the differences, AR(1) differences
    (rho 0.3, sd 0.006). A level shift brk from 2023Q1 (the planted break)."""
    idx = pd.period_range("2010Q1", end, freq="Q")
    T = len(idx)
    q = np.array([p.quarter for p in idx])
    seas = np.array([0.0, 0.012, 0.006, -0.008])[q - 1]
    e = rng.normal(0, 0.006, T)
    if dgp == "ts":
        u = np.zeros(T)
        rho = 0.7
        u[0] = e[0] / np.sqrt(1 - rho ** 2)
        for t in range(1, T):
            u[t] = rho * u[t - 1] + e[t]
        y = 13.0 + 0.005 * np.arange(T) + seas + u
        for j, p in enumerate(idx):
            if pd.Period("2020Q2", "Q") <= p <= pd.Period("2021Q4", "Q"):
                y[j] -= 0.05 * 0.7 ** (p - pd.Period("2020Q2", "Q")).n
    else:
        d = np.zeros(T)
        rho = 0.3
        for t in range(1, T):
            d[t] = rho * d[t - 1] + e[t]
        y = 13.0 + np.cumsum(0.005 + d) + seas
    y = y + brk * (idx >= pd.Period("2023Q1", "Q"))
    return pd.Series(y, index=idx)
