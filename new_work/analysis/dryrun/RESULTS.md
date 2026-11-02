# Paper 2 dry run: results (simulated data only, 2026-10-31)

Author go-ahead 2026-10-31. Run as built (DESIGN.md; scenarios, seeds, 2,000 replications per
scenario and criteria unchanged) after one code fix (below). No Paper 2 file was downloaded or
opened; every layout is the simulated stand-in of DESIGN.md section 2. Files: `summary.json`
(statistics and pass flags, `p2_dryrun summarize`), `power9.json` (rule 9, `p2_power9`, from the
stored replications), `timing.json` (re-measured probe, 5 replications a part on core 5:
6.66 core-hours, 1.1 h on 6 cores projected, 0.24 GB a process).

**Run.** 108 scenarios, one process per scenario on cores 5, 6, 7, 8, 9, 15 (`taskset`, single
BLAS thread, in-code guard before each), longest first, tmux; scheduler log
`~/ai-labor-program/logs/p2_dryrun_full_20261031.log`. 16:20–18:12, **1.9 h wall; 10.1
core-hours** (completed scenarios) (H1 large about 1,400 s and H1 small about 900 s a scenario: 0.7 and 0.45 s per
replication, about twice the single-process probe, with 12 jobs on the machine). Peak 0.28 GB a
process. At 17:41 MemAvailable fell to 39.9 GB (the Paper 3b chunks running beside it on other
cores); four H1 small scenarios stopped under the 40 GB rule and were re-run from the start by the
scheduler; every scenario has 2,000 replications.

**Code fix before the full run (logged in docs/decisions.md).** The first launch stopped in
`h1_large_phi1_b1+2D`, replication 207: `binom_fit_batch` (the fast H1/H3 PPML form) raised
"Singular matrix" for a one-occupation placebo set (k1 = 1 of K = 4 titles) whose offset is far
from the rest. The binomial MLE is finite there (the set's fitted share is k1/K), but undamped
Newton overshot and diverged. Fix: step-halving when a Newton step would lower the concave log
likelihood (`p2_estimators._halve`, in `binom_fit` and `binom_fit_batch`). Every fit that converged
before follows identical iterates (the first 15 replications of two scenarios agree with the old
code to 0.0); a new test reproduces the failing case. Partial outputs of the first launch were
deleted and the whole run restarted.

## Checks against the pre-set criteria

Monte Carlo SE of a 5% rate at 2,000 replications: 0.49 points; of a 95% coverage: 0.49 points.

| Check | Criterion | Result | Verdict |
|---|---|---|---|
| 1 H1 β₁ bias (20 β₁ scenarios) | \|bias\| ≤ 2 MCSE | 15 of 20 pass; failures in the large layout (e.g. −0.0016, MCSE 0.0007; −0.0022) and small φ 3 (+0.0085, −0.0054; MCSE 0.0026) | **FAILED** (5 of 20) |
| 1 H1 β₁ 95% CR1 coverage | 93–97% | large layout 0.918–0.933 (12 of 20 pass overall; small layout 0.934–0.954 all pass) | **FAILED** (8 of 20, all large layout) |
| 1 H1 permutation size (β = 0) | 4–6% | large φ 1 0.0375, large φ 3 0.0245, small φ 1 0.043, small φ 3 0.0435 (MCSE ≈ 0.004) | **FAILED** (2 of 4: large layout under-sized) |
| 1 H1 β₁ when β₃ ≠ 0 | (same bias rule; β₁ = 0 planted) | biased in all 18 β₃ scenarios: +0.050 to +0.065 at β₃ = +1, −0.020 to −0.027 at −1, ±0.007 to 0.012 at ±Δ. H1's equation has no software-group term, so a planted group effect leaks into the exposure gradient | **FAILED** (18 of 18; a property of the specification, reported for the author) |
| 1 H3 β₃ bias | \|bias\| ≤ 2 MCSE | 16 of 36 pass; biases up to +0.12 (small φ 3, β₃ = +1) and +0.03 in large φ 3 | **FAILED** (20 of 36) |
| 1 H3 95% randomisation-interval coverage | 93–97% | large layout 1.000 in every scenario; small 0.952–0.998 (6 of 36 pass) | **FAILED** (30 of 36: over-coverage) |
| 1/2 H3 placebo-set size (β = 0) | 4–6% | 0.000, 0.000 (large φ 1, 3), 0.009, 0.032 (small) | **FAILED** (4 of 4: under-sized) |
| 2 power curves | recorded | `summary.json` (`power_curve`) and below | reported |
| 3 H2 bias | \|bias\| ≤ 2 MCSE | 84 of 84 pass | pass |
| 3 H2 95% CR3 coverage of κθ | 93–97% | 0.943–0.972; 83 of 84 pass (n 300, κ 0.8, θ −0.20, all statements: 0.972) | **FAILED** (1 of 84, by 0.002; MCSE 0.004) |
| 3 H2 size, primary sample | (reported; MDE) | 0.044–0.058 | reported |
| 4 H4 aggregation | exact (unit test) | passes | pass |
| 4 H4 bias | \|bias\| ≤ 2 MCSE | 5 of 20 pass; employment sd 0.2: +0.036 to +0.044 at every β₄ (0.8 Δ; MCSE 0.004) | **FAILED** (15 of 20) |
| 4 H4 95% inverted-interval coverage | 93–97% | 0.965–0.982 (6 of 20 pass) | **FAILED** (14 of 20: over-coverage) |
| 4 H4 size (β = 0, reported) | (4–6% band of check 2) | 0.026, 0.035, 0.034, 0.018 (MCSE ≈ 0.004) | **FAILED** under check 2's band |
| 5 S5 "does it matter" rule | exact (unit test) | passes | pass |
| 5 S5 matching-branch 95% coverage | 90–98% | RW DGP 0.784–0.807; TS DGP 0.847–0.870 | **FAILED** (10 of 10) |
| 5 S5 agreement with the planted classification | ≥ 80% | RW 0.355–0.405; TS 0.515–0.699. The pre-test picks the matching branch in 0.85–0.88 of RW replications but only 0.17–0.20 of TS replications (AR(1) ρ 0.7, T = 66) | **FAILED** (10 of 10) |
| 6 text code | exact (60 unit cases) | passes | pass |
| 7 rater bookkeeping | determinism | passes with the stand-in rater; the real rater is not built | pass (stand-in) |
| 8 shape check | real layout | not runnable before the layout check | not run |

H1 wording gate at β = 0 (section 8, pre-trend Wald 5%): descriptive in 3.4%, 6.1%, 4.1%, 5.6% of
replications (large φ 1, 3; small φ 1, 3).

## Rule 9 power report (`power9.json`)

Δ: H1 and H3 log 1.25 = 0.223, H2 0.10 (true-label units; labels use κΔ in rated units), H4 0.05
(employment) and 0.03 (wages). MCSE of every rate ≤ 0.011.

| Test, cell | Power at 0 / ½Δ / Δ / 1½Δ / 2Δ | Equivalence label at 0 (Holm worst case) | Type S / M at Δ | Median 90% / 95% width (Δ) |
|---|---|---|---|---|
| H1 permutation, large φ 1 (planted 0, Δ, 2Δ) | 0.037 / — / 1.000 / — / 1.000 (CR1 shift: 0.080 / 0.934 / 1.000 / 1.000 / 1.000) | 0.988 | 0 / 1.00 | 0.43 / 0.51 |
| H1, large φ 3 | 0.025 / — / 0.957 / — / 1.000 (shift 0.070 / 0.577 / 0.977 / 1 / 1) | 0.982 | 0 / 1.00 | 0.74 / 0.89 |
| H1, small φ 1 | 0.043 / — / 0.905 / — / 1.000 (shift 0.049 / 0.385 / 0.918 / 0.999 / 1) | 0.916 | 0 / 1.04 | 0.96 / 1.15 |
| H1, small φ 3 | 0.043 / — / 0.477 / — / 0.973 (shift 0.061 / 0.179 / 0.490 / 0.821 / 0.969) | 0.242 | 0 / 1.37 | 1.66 / 1.98 |
| H3 randomisation, large φ 1 / φ 3 | 0 at every grid point | not computable (no 90% RI interval stored) | — | 95%: 11.9 / 16.9 |
| H3, small φ 1 | 0.009 / 0.010 / 0.011 / 0.018 / 0.025 | — | 0.17 / 7.4 | 95%: 13.0 |
| H3, small φ 3 | 0.032 / 0.032 / 0.034 / 0.041 / 0.046 | — | 0.28 / 9.6 | 95%: 18.0 |
| H4 employment sd 0.1 | 0.026 / 0.037 / 0.060 / 0.097 / 0.144 | 0.000 | — / 4.7 | 6.8 / 8.1 |
| H4 employment sd 0.2 | 0.035 / 0.038 / 0.046 / 0.059 / 0.075 | 0.000 | — / 9.2 | 13.9 / 16.7 |
| H4 wages sd 0.05 | 0.034 / 0.038 / 0.065 / 0.118 / 0.189 | 0.000 | — / 4.1 | 5.8 / 7.0 |
| H4 wages sd 0.1 | 0.018 / 0.021 / 0.027 / 0.041 / 0.053 | 0.000 | — / 7.7 | 11.6 / 14.0 |
| H2 primary, n 300, κ 0.4 (planted 0, ½Δ, Δ, 2Δ) | 0.044 / 0.126 / 0.360 / — / 0.880 | 0.024 | 0 / 1.60 | 2.0 / 2.4 (κΔ units) |
| H2, n 300, κ 0.6 | 0.050 / 0.222 / 0.686 / — / 0.999 | 0.594 | 0 / 1.17 | 1.3 / 1.6 |
| H2, n 300, κ 0.8 | 0.058 / 0.404 / 0.923 / — / 1.000 | 0.924 | 0 / 1.04 | 0.9 / 1.1 |
| H2, n 100, κ 0.4 | 0.048 / 0.060 / 0.128 / — / 0.411 | 0.000 | 0 / 2.52 | 3.5 / 4.2 |
| H2, n 100, κ 0.6 | 0.051 / 0.106 / 0.282 / — / 0.770 | 0.008 | 0 / 1.77 | 2.2 / 2.7 |
| H2, n 100, κ 0.8 | 0.052 / 0.161 / 0.471 / — / 0.965 | 0.327 | 0 / 1.34 | 1.6 / 1.9 |

The exact H3/H4 power curves beyond 2Δ (`summary.json`): H3 large φ 1 reaches 0.50 only at 6Δ
and 0.98 at 8Δ; H4 employment sd 0.1 reaches 0.50 at 4Δ and 0.86 at 6Δ. MDE (80%, 5%, from the
mean se at β = 0): H1 0.084 (large φ 1, 0.38Δ) to 0.318 (small φ 3, 1.4Δ); H2 primary 0.065–0.069
(n 300) and 0.110–0.119 (n 100) in rated units. Stress: H1 power at Δ falls from 1.000 (large φ 1)
to 0.477 (small φ 3); H2 from 0.923 (n 300, κ 0.8) to 0.128 (n 100, κ 0.4). Family power (Holm
over H1 large φ 1 and H2 n 300 κ 0.6, both at +Δ; independent simulations paired by replication):
at least one 1.000, both 0.686 (0.010). Rule 9.7 does not apply.

Plain reading (no verdicts): H1 and H2 work as designed in most cells (H1's CR1 interval
under-covers slightly in the large layout, and its permutation test is conservative there). H3's
placebo-set test and H4's placebo-triple test are almost powerless at Δ and their intervals are
6–18 Δ wide, so as built they would label nearly every outcome "inconclusive". The S5 pre-test
rarely recognises the trend-stationary DGP at T = 66. The H4 employment bias at sd 0.2 looks like
a Jensen term from aggregating members with noisy log changes (not investigated further: no
design change was made).

**Re-checks after the author's decisions (2026-11-02): `RECHECK.md`.** The H4 rows above used the
wrong truth (β<sub>4</sub> instead of the estimand β<sub>4</sub> + J<sub>g</sub>, DESIGN.md 10.4);
the corrected numbers are in RECHECK.md section 1 and in the regenerated `summary.json` and
`power9.json` (H4 entries only). The table above is kept as first reported.

**Author decisions on the re-check (2026-11-02):** all as recommended (RECHECK.md, last section);
no dry-run decision remains open.
