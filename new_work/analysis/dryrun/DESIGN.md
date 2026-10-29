# Paper 2 dry run: design note (built and timed, not run)

Preregistration section 13 (preregistration/p2_new_work.md). Written 2026-10-29 with the code, before
any full Monte Carlo run. **Status: BUILD and TIME only.** The full dry run has not been run; the
author schedules it. Nothing here is a result.

**Everything is simulated.** No Paper 2 file has been downloaded or opened, and the layout check
(section 0.1 step 2) has not been done. Section 13 asks for outcomes "simulated on the real layout
(real occupation list, real write-in counts, real exposure)". The real layout does not exist yet,
so every layout below is a **simulated stand-in** (`src/ailabor/analysis/p2_sim.py`). Checks 1–5
are to be repeated on the real layout after the layout check, with the same criteria and seeds.
The only inputs taken from outside the simulation are exposure-side facts the preregistration
already lists as seen (section 0.2): the task-level beta moments and the software members' May 2021
employment and exposure percentiles. No outcome was used.

Code: `src/ailabor/analysis/p2_text.py` (title and task rules), `p2_estimators.py` (H1–H4, S5,
reporting), `p2_secondary.py` (S1, S2, S4, S7, ν, heterogeneity, rater bookkeeping), `p2_sim.py`
(simulated layouts and outcomes), `p2_dryrun.py` (compute guard, Monte Carlo, timing, report,
summary), `config/p2_prereg.yaml` (lists and settings). Tests: `tests/unit/test_p2_titles.py`,
`tests/unit/test_p2_dryrun.py`, `tests/estimators/test_p2_ppml_gradient.py`, `test_p2_randinf.py`,
`test_p2_within_gap.py`, `test_p2_trend_extrap.py`, `test_p2_secondary.py`,
`tests/crosscheck/test_p2_fixest.py`. 130 pass, 1 skipped (rapidfuzz not installed).

## 1. Compute rules (in code)

`p2_dryrun.check_compute` runs before every command: the run's core (16 by default, `P2_CORE`)
must be idle, at least 3 other cores must be idle machine-wide (busy share below 25% over 2 s), and
MemAvailable must be at least 40 GB; otherwise it stops. During a run, `mem_check` before every
replication and a watchdog thread every 10 s stop the run if MemAvailable falls below 40 GB. The
process pins itself to the core (`sched_setaffinity`) and sets single-threaded BLAS (environment
variables before numpy loads, plus threadpoolctl). `guard -- CMD` applies the same checks to any
other command (the tests were run this way). Logs: `logs/p2_dryrun.log`, `logs/p2_dryrun_timing.log`.

## 2. What is simulated (assumptions that set the noise)

**H1/H3 layout (`h1_layout`).** 530 occupations in 23 major groups; major group 15 has 20
occupations, five of them the software group (three codes), data scientists and research
scientists, at the exposure percentiles of section 0.2 (97th, 93rd, 72nd; 92nd; 80th) and their May
2021 employment. Exposure: major-group effect plus noise, standardised with employment weights
(section 5). Write-ins: 40,000 per sample in 2019 and 2024, 30,000 in 2009 (the files' sizes are
unknown before layout), allocated by employment^0.9 with lognormal noise (sd 0.5), at least 5 per
occupation. New-title rates: occupation effects lognormal (sd 0.8), base rate set so that a sample
has about 2,000 new titles ("large", section 12's larger assumption) or 500 ("small"); the software
group about 40 (large) or 10 (small) a sample. Counts: gamma–Poisson with variance φ·mean, φ ∈
{1, 3}. 2009 counts are drawn on 2018 codes and summed to simulated 2002 codes (90% one-to-one, 10%
split two or three ways); the analysis maps them back with the employment-share allocation, 50
draws, as section 8 requires. No pre-trend is planted (β<sub>pre</sub> = 0).

**H2 layout (`h2_layout`).** About N/0.8 incumbent new statements (N = 300 or 100 after the
AI-mention exclusion; 20% flagged), 1 + Poisson(1.5) per updated occupation, two comparators each
(2% flagged). True labels from a latent model calibrated to section 0.2 (mean beta 0.30,
occupation sd 0.21, share E1 or E2 0.47; within-occupation sd 0.284 against 0.30):

```math
u_i = \gamma_o + (s + \eta_o)\,\text{New}_i + 1.0\,\text{Flag}_i + \varepsilon_i,\qquad \gamma_o \sim N(0, 0.904^2),\ \eta_o \sim N(0, 0.3^2),\ \varepsilon_i \sim N(0,1)
```

with E0 below 0.101, E2 (0.5) up to 1.518, E1 (1) above. η<sub>o</sub> makes the gap differ by
occupation (the reason for clustering). The shift s is solved so that the OLS-weighted true-label
gap equals the planted θ. The rater keeps the true label with probability κ and otherwise draws from
the population marginal, so Cohen's κ is κ in expectation and the rated gap, the estimand of section
1, is κ·θ. Coverage is judged against κ·θ; bias against θ itself (attenuation) is shown beside it.

**H4 layout (`h4_layout`).** 420 consistent occupations, employment lognormal (median about
120,000); software members at their May 2021 sizes; residual sd proportional to emp^−0.25 and scaled
so that the median random donor triple's residual sd is 0.10 or 0.20 (employment) and 0.05 or 0.10
(wages), section 12's guesses (Q6 would replace them with the sd of the 2013→2019 residuals, which
needs real OEWS data and is not done here). Long-difference coefficients a = 0.02, b = −0.01,
c = 0.3; β<sub>4</sub> is added to each member's change, so the aggregate's log change moves by
exactly β<sub>4</sub>.

**S5 series (`s5_series`).** Quarterly log employment 2010Q1–2026Q2. Trend-stationary: trend
0.005 a quarter, quarter effects, AR(1) ρ = 0.7 (innovation sd 0.006), a transitory COVID dip.
Random walk with drift 0.005, AR(1) differences (ρ = 0.3, sd 0.006). Planted level break from
2023Q1.

## 3. Checks, statistics and pass criteria

Numbers from section 13 where it gives them; **proposals** (marked) where it does not, for the
author to confirm before the run. Monte Carlo standard errors (MCSE) are reported beside every rate.

| Check (section 13) | Statistic | Pass criterion | Source |
|---|---|---|---|
| 1. H1/H3 PPML | bias of β̂<sub>1</sub>, β̂<sub>3</sub> | \|bias\| ≤ 2 MCSE of the mean | 13.1 ("within simulation error"); 2 MCSE is the proposal |
| 1. | 95% coverage of β<sub>1</sub> (CR1 normal interval) and of β<sub>3</sub> (inverted randomisation interval) | 93–97% | 13.1 |
| 1. | size at β = 0: H1 permutation test (999 draws), H3 placebo-set test | 4–6% | 13.1 |
| 1. | MDE (80% power, 5%) from the mean se and from the MC sd; power at Δ from the planted scenarios | recorded | 13.1, 12 |
| 2. H3/H4 randomisation | size at β = 0 | 4–6% | 13.2 |
| 2. | power curve over β (0.5Δ to 12Δ, exact from the null replications; checked against planted ±Δ, ±2Δ, ±1) | recorded | 13.2 |
| 3. H2 | 95% coverage of κ·θ (CR3, t(G − 1)), primary and all-statement samples | 93–97% | 13.3 |
| 3. | MDE in rated units and in true-label units (MDE/κ) | recorded | 13.3 |
| 4. H4 | aggregated-unit code reproduces hand-computed group sums | exact (unit test) | 13.4 (passes) |
| 4. | bias of β̂<sub>4</sub>; 95% coverage of the inverted interval | \|bias\| ≤ 2 MCSE; 93–97% (proposal: 13.4 gives no band) | proposal |
| 5. S5 | "does it matter" rule on constructed cases | exact (unit test) | 13.5 (passes) |
| 5. | 95% coverage of the planted break by the branch matching the DGP | 90–98% (**proposal**) | proposal |
| 5. | agreement of the classification with the planted truth (the rule applied to both branches centred at the planted break with their median half-widths) | ≥ 80% (**proposal**) | proposal: 13.5's "matches the planted truth" is not operational for a rule defined on sample intervals |
| 6. Text code | normaliser, matcher, task diff, AI-mention flag (including "prompt" as "timely") on synthetic text | exact recovery | 13.6 (passes: 60 unit cases) |
| 7. Rater | determinism on rerun; validation of 4.4 | identical digests; statistics reported, no threshold | 13.7 (bookkeeping passes with a stand-in rater; the real rater is not built) |
| 8. Shape check | full pipeline on the real files' shapes | runs | 13.8: needs the layout check; not run. `report` runs every estimator once on the simulated layout |

**Size band and replications.** With 500 replications the MCSE of a 5% rejection rate is 0.97
percentage points, so the 4–6% band is ±1 MCSE: an exactly sized test fails it about one time in
three. The 93–97% coverage band is about ±2 MCSE. This is reported, not changed (question 1).

## 4. Scenarios, replications and seeds

Each scenario's random stream is `numpy.random.default_rng(seed)` with the seed list shown (a
SeedSequence entropy: base 20261029, part index, scenario index), one process per scenario. Layout
seeds are fixed in code (H1 2, H2 3, H4 4). Δ: H1 and H3 log 1.25 = 0.2231, H2 0.10, H4a 0.05, H4b
0.03, S5 0.05 (section 2).

**H1** (36 scenarios, 500 replications each)

| Scenario | Seed (SeedSequence entropy) | Settings |
|---|---|---|
| `h1_large_phi1_b1+0D` | [20261029, 0, 0] | size=large, phi=1, beta1=0, beta3=0 |
| `h1_large_phi1_b1+1D` | [20261029, 0, 1] | size=large, phi=1, beta1=0.2231, beta3=0 |
| `h1_large_phi1_b1-1D` | [20261029, 0, 2] | size=large, phi=1, beta1=-0.2231, beta3=0 |
| `h1_large_phi1_b1+2D` | [20261029, 0, 3] | size=large, phi=1, beta1=0.4463, beta3=0 |
| `h1_large_phi1_b1-2D` | [20261029, 0, 4] | size=large, phi=1, beta1=-0.4463, beta3=0 |
| `h1_large_phi1_b3+D` | [20261029, 0, 5] | size=large, phi=1, beta1=0, beta3=0.2231 |
| `h1_large_phi1_b3-D` | [20261029, 0, 6] | size=large, phi=1, beta1=0, beta3=-0.2231 |
| `h1_large_phi1_b3+1` | [20261029, 0, 7] | size=large, phi=1, beta1=0, beta3=1 |
| `h1_large_phi1_b3-1` | [20261029, 0, 8] | size=large, phi=1, beta1=0, beta3=-1 |
| `h1_large_phi3_b1+0D` | [20261029, 0, 9] | size=large, phi=3, beta1=0, beta3=0 |
| `h1_large_phi3_b1+1D` | [20261029, 0, 10] | size=large, phi=3, beta1=0.2231, beta3=0 |
| `h1_large_phi3_b1-1D` | [20261029, 0, 11] | size=large, phi=3, beta1=-0.2231, beta3=0 |
| `h1_large_phi3_b1+2D` | [20261029, 0, 12] | size=large, phi=3, beta1=0.4463, beta3=0 |
| `h1_large_phi3_b1-2D` | [20261029, 0, 13] | size=large, phi=3, beta1=-0.4463, beta3=0 |
| `h1_large_phi3_b3+D` | [20261029, 0, 14] | size=large, phi=3, beta1=0, beta3=0.2231 |
| `h1_large_phi3_b3-D` | [20261029, 0, 15] | size=large, phi=3, beta1=0, beta3=-0.2231 |
| `h1_large_phi3_b3+1` | [20261029, 0, 16] | size=large, phi=3, beta1=0, beta3=1 |
| `h1_large_phi3_b3-1` | [20261029, 0, 17] | size=large, phi=3, beta1=0, beta3=-1 |
| `h1_small_phi1_b1+0D` | [20261029, 0, 18] | size=small, phi=1, beta1=0, beta3=0 |
| `h1_small_phi1_b1+1D` | [20261029, 0, 19] | size=small, phi=1, beta1=0.2231, beta3=0 |
| `h1_small_phi1_b1-1D` | [20261029, 0, 20] | size=small, phi=1, beta1=-0.2231, beta3=0 |
| `h1_small_phi1_b1+2D` | [20261029, 0, 21] | size=small, phi=1, beta1=0.4463, beta3=0 |
| `h1_small_phi1_b1-2D` | [20261029, 0, 22] | size=small, phi=1, beta1=-0.4463, beta3=0 |
| `h1_small_phi1_b3+D` | [20261029, 0, 23] | size=small, phi=1, beta1=0, beta3=0.2231 |
| `h1_small_phi1_b3-D` | [20261029, 0, 24] | size=small, phi=1, beta1=0, beta3=-0.2231 |
| `h1_small_phi1_b3+1` | [20261029, 0, 25] | size=small, phi=1, beta1=0, beta3=1 |
| `h1_small_phi1_b3-1` | [20261029, 0, 26] | size=small, phi=1, beta1=0, beta3=-1 |
| `h1_small_phi3_b1+0D` | [20261029, 0, 27] | size=small, phi=3, beta1=0, beta3=0 |
| `h1_small_phi3_b1+1D` | [20261029, 0, 28] | size=small, phi=3, beta1=0.2231, beta3=0 |
| `h1_small_phi3_b1-1D` | [20261029, 0, 29] | size=small, phi=3, beta1=-0.2231, beta3=0 |
| `h1_small_phi3_b1+2D` | [20261029, 0, 30] | size=small, phi=3, beta1=0.4463, beta3=0 |
| `h1_small_phi3_b1-2D` | [20261029, 0, 31] | size=small, phi=3, beta1=-0.4463, beta3=0 |
| `h1_small_phi3_b3+D` | [20261029, 0, 32] | size=small, phi=3, beta1=0, beta3=0.2231 |
| `h1_small_phi3_b3-D` | [20261029, 0, 33] | size=small, phi=3, beta1=0, beta3=-0.2231 |
| `h1_small_phi3_b3+1` | [20261029, 0, 34] | size=small, phi=3, beta1=0, beta3=1 |
| `h1_small_phi3_b3-1` | [20261029, 0, 35] | size=small, phi=3, beta1=0, beta3=-1 |

**H2** (42 scenarios, 500 replications each)

| Scenario | Seed (SeedSequence entropy) | Settings |
|---|---|---|
| `h2_n300_k0.4_th+0.00` | [20261029, 1, 0] | n_new=300, kappa=0.4, theta_true=0 |
| `h2_n300_k0.4_th+0.05` | [20261029, 1, 1] | n_new=300, kappa=0.4, theta_true=0.05 |
| `h2_n300_k0.4_th-0.05` | [20261029, 1, 2] | n_new=300, kappa=0.4, theta_true=-0.05 |
| `h2_n300_k0.4_th+0.10` | [20261029, 1, 3] | n_new=300, kappa=0.4, theta_true=0.1 |
| `h2_n300_k0.4_th-0.10` | [20261029, 1, 4] | n_new=300, kappa=0.4, theta_true=-0.1 |
| `h2_n300_k0.4_th+0.20` | [20261029, 1, 5] | n_new=300, kappa=0.4, theta_true=0.2 |
| `h2_n300_k0.4_th-0.20` | [20261029, 1, 6] | n_new=300, kappa=0.4, theta_true=-0.2 |
| `h2_n300_k0.6_th+0.00` | [20261029, 1, 7] | n_new=300, kappa=0.6, theta_true=0 |
| `h2_n300_k0.6_th+0.05` | [20261029, 1, 8] | n_new=300, kappa=0.6, theta_true=0.05 |
| `h2_n300_k0.6_th-0.05` | [20261029, 1, 9] | n_new=300, kappa=0.6, theta_true=-0.05 |
| `h2_n300_k0.6_th+0.10` | [20261029, 1, 10] | n_new=300, kappa=0.6, theta_true=0.1 |
| `h2_n300_k0.6_th-0.10` | [20261029, 1, 11] | n_new=300, kappa=0.6, theta_true=-0.1 |
| `h2_n300_k0.6_th+0.20` | [20261029, 1, 12] | n_new=300, kappa=0.6, theta_true=0.2 |
| `h2_n300_k0.6_th-0.20` | [20261029, 1, 13] | n_new=300, kappa=0.6, theta_true=-0.2 |
| `h2_n300_k0.8_th+0.00` | [20261029, 1, 14] | n_new=300, kappa=0.8, theta_true=0 |
| `h2_n300_k0.8_th+0.05` | [20261029, 1, 15] | n_new=300, kappa=0.8, theta_true=0.05 |
| `h2_n300_k0.8_th-0.05` | [20261029, 1, 16] | n_new=300, kappa=0.8, theta_true=-0.05 |
| `h2_n300_k0.8_th+0.10` | [20261029, 1, 17] | n_new=300, kappa=0.8, theta_true=0.1 |
| `h2_n300_k0.8_th-0.10` | [20261029, 1, 18] | n_new=300, kappa=0.8, theta_true=-0.1 |
| `h2_n300_k0.8_th+0.20` | [20261029, 1, 19] | n_new=300, kappa=0.8, theta_true=0.2 |
| `h2_n300_k0.8_th-0.20` | [20261029, 1, 20] | n_new=300, kappa=0.8, theta_true=-0.2 |
| `h2_n100_k0.4_th+0.00` | [20261029, 1, 21] | n_new=100, kappa=0.4, theta_true=0 |
| `h2_n100_k0.4_th+0.05` | [20261029, 1, 22] | n_new=100, kappa=0.4, theta_true=0.05 |
| `h2_n100_k0.4_th-0.05` | [20261029, 1, 23] | n_new=100, kappa=0.4, theta_true=-0.05 |
| `h2_n100_k0.4_th+0.10` | [20261029, 1, 24] | n_new=100, kappa=0.4, theta_true=0.1 |
| `h2_n100_k0.4_th-0.10` | [20261029, 1, 25] | n_new=100, kappa=0.4, theta_true=-0.1 |
| `h2_n100_k0.4_th+0.20` | [20261029, 1, 26] | n_new=100, kappa=0.4, theta_true=0.2 |
| `h2_n100_k0.4_th-0.20` | [20261029, 1, 27] | n_new=100, kappa=0.4, theta_true=-0.2 |
| `h2_n100_k0.6_th+0.00` | [20261029, 1, 28] | n_new=100, kappa=0.6, theta_true=0 |
| `h2_n100_k0.6_th+0.05` | [20261029, 1, 29] | n_new=100, kappa=0.6, theta_true=0.05 |
| `h2_n100_k0.6_th-0.05` | [20261029, 1, 30] | n_new=100, kappa=0.6, theta_true=-0.05 |
| `h2_n100_k0.6_th+0.10` | [20261029, 1, 31] | n_new=100, kappa=0.6, theta_true=0.1 |
| `h2_n100_k0.6_th-0.10` | [20261029, 1, 32] | n_new=100, kappa=0.6, theta_true=-0.1 |
| `h2_n100_k0.6_th+0.20` | [20261029, 1, 33] | n_new=100, kappa=0.6, theta_true=0.2 |
| `h2_n100_k0.6_th-0.20` | [20261029, 1, 34] | n_new=100, kappa=0.6, theta_true=-0.2 |
| `h2_n100_k0.8_th+0.00` | [20261029, 1, 35] | n_new=100, kappa=0.8, theta_true=0 |
| `h2_n100_k0.8_th+0.05` | [20261029, 1, 36] | n_new=100, kappa=0.8, theta_true=0.05 |
| `h2_n100_k0.8_th-0.05` | [20261029, 1, 37] | n_new=100, kappa=0.8, theta_true=-0.05 |
| `h2_n100_k0.8_th+0.10` | [20261029, 1, 38] | n_new=100, kappa=0.8, theta_true=0.1 |
| `h2_n100_k0.8_th-0.10` | [20261029, 1, 39] | n_new=100, kappa=0.8, theta_true=-0.1 |
| `h2_n100_k0.8_th+0.20` | [20261029, 1, 40] | n_new=100, kappa=0.8, theta_true=0.2 |
| `h2_n100_k0.8_th-0.20` | [20261029, 1, 41] | n_new=100, kappa=0.8, theta_true=-0.2 |

**H4** (20 scenarios, 500 replications each)

| Scenario | Seed (SeedSequence entropy) | Settings |
|---|---|---|
| `h4_emp_sd0.1_b+0D` | [20261029, 2, 0] | outcome=emp, sd=0.1, beta4=0 |
| `h4_emp_sd0.1_b+1D` | [20261029, 2, 1] | outcome=emp, sd=0.1, beta4=0.05 |
| `h4_emp_sd0.1_b-1D` | [20261029, 2, 2] | outcome=emp, sd=0.1, beta4=-0.05 |
| `h4_emp_sd0.1_b+2D` | [20261029, 2, 3] | outcome=emp, sd=0.1, beta4=0.1 |
| `h4_emp_sd0.1_b-2D` | [20261029, 2, 4] | outcome=emp, sd=0.1, beta4=-0.1 |
| `h4_emp_sd0.2_b+0D` | [20261029, 2, 5] | outcome=emp, sd=0.2, beta4=0 |
| `h4_emp_sd0.2_b+1D` | [20261029, 2, 6] | outcome=emp, sd=0.2, beta4=0.05 |
| `h4_emp_sd0.2_b-1D` | [20261029, 2, 7] | outcome=emp, sd=0.2, beta4=-0.05 |
| `h4_emp_sd0.2_b+2D` | [20261029, 2, 8] | outcome=emp, sd=0.2, beta4=0.1 |
| `h4_emp_sd0.2_b-2D` | [20261029, 2, 9] | outcome=emp, sd=0.2, beta4=-0.1 |
| `h4_wage_sd0.05_b+0D` | [20261029, 2, 10] | outcome=wage, sd=0.05, beta4=0 |
| `h4_wage_sd0.05_b+1D` | [20261029, 2, 11] | outcome=wage, sd=0.05, beta4=0.03 |
| `h4_wage_sd0.05_b-1D` | [20261029, 2, 12] | outcome=wage, sd=0.05, beta4=-0.03 |
| `h4_wage_sd0.05_b+2D` | [20261029, 2, 13] | outcome=wage, sd=0.05, beta4=0.06 |
| `h4_wage_sd0.05_b-2D` | [20261029, 2, 14] | outcome=wage, sd=0.05, beta4=-0.06 |
| `h4_wage_sd0.1_b+0D` | [20261029, 2, 15] | outcome=wage, sd=0.1, beta4=0 |
| `h4_wage_sd0.1_b+1D` | [20261029, 2, 16] | outcome=wage, sd=0.1, beta4=0.03 |
| `h4_wage_sd0.1_b-1D` | [20261029, 2, 17] | outcome=wage, sd=0.1, beta4=-0.03 |
| `h4_wage_sd0.1_b+2D` | [20261029, 2, 18] | outcome=wage, sd=0.1, beta4=0.06 |
| `h4_wage_sd0.1_b-2D` | [20261029, 2, 19] | outcome=wage, sd=0.1, beta4=-0.06 |

**S5** (10 scenarios, 500 replications each)

| Scenario | Seed (SeedSequence entropy) | Settings |
|---|---|---|
| `s5_ts_b+0D` | [20261029, 3, 0] | dgp=ts, brk=0 |
| `s5_ts_b+1D` | [20261029, 3, 1] | dgp=ts, brk=0.05 |
| `s5_ts_b-1D` | [20261029, 3, 2] | dgp=ts, brk=-0.05 |
| `s5_ts_b+2D` | [20261029, 3, 3] | dgp=ts, brk=0.1 |
| `s5_ts_b-2D` | [20261029, 3, 4] | dgp=ts, brk=-0.1 |
| `s5_rw_b+0D` | [20261029, 3, 5] | dgp=rw, brk=0 |
| `s5_rw_b+1D` | [20261029, 3, 6] | dgp=rw, brk=0.05 |
| `s5_rw_b-1D` | [20261029, 3, 7] | dgp=rw, brk=-0.05 |
| `s5_rw_b+2D` | [20261029, 3, 8] | dgp=rw, brk=0.1 |
| `s5_rw_b-2D` | [20261029, 3, 9] | dgp=rw, brk=-0.1 |

## 5. Choices the preregistration leaves open (made in the build; none changes a margin, estimator of record or decision rule)

Each is logged in docs/decisions.md (2026-10-29) and needs the author's confirmation before the
freeze.

1. **Fast form of the H1/H3 PPML.** With two samples, occupation-effect PPML equals a binomial logit
   of the later count on the occupation's total (Poisson–multinomial equivalence). The Monte Carlo
   and the randomisation tests use it; pyfixest `fepois` stays the estimator of record. They agree
   to 1e-8 (estimate) and 1e-6 (CR1 se), and both agree with R fixest (tests). pyfixest's fepois
   reports normal (not t) p-values and intervals, and so does the fast form.
2. **H3 placebo fits leave out the real group** (and data and research scientists) rather than
   leaving them unlabelled. This makes the placebo distribution independent of the hypothesised
   β<sub>3</sub>, so the interval inverts exactly. Leaving them in unlabelled would need refits at
   every grid point. Exact and grid inversion agree (test).
3. **Separated placebo sets** (no new title in one sample) have no finite PPML estimate. They are
   left out of the reference distribution and counted. In the large simulated layout this was
   about 460 of about 2,390 sets per replication in the timing runs (small occupations).
   Alternatives: count them as extreme (then the interval is infinite whenever more than 5% of sets
   separate), or restrict donors by a minimum count (question 3).
4. **p-value of the placebo tests.** Section 6.3 says "the share of placebo |β<sub>3</sub>| at least
   as large"; that share is the p-value used for the label. The (1 + #)/(1 + N) version is recorded
   beside it.
5. **H4 placebo groups:** 2,000 random triples of donors with May 2019 employment of at least 50,000
   (section 6.4 gives no number; H3's 2,000 is used). The real group, data and research scientists
   are not donors. As in H3, the real group has its own term, so the interval inverts exactly.
6. **H2 CR3 scaling.** pyfixest's CRV3 is the leave-one-cluster-out sum of squares times
   G/(G − 1) × (N − 1)/(N − 2); clubSandwich's CR3 has no factor; the textbook jackknife uses
   (G − 1)/G. The code follows pyfixest (the estimator of record) and records the others. CR2 is
   computed in R only (tests/crosscheck), as section 6.2 names clubSandwich as the reference.
7. **S5 pretest rule.** Trend-stationary branch when ADF (AIC lags) rejects a unit root and KPSS
   (automatic bandwidth) does not reject trend stationarity, both at 5%; random walk otherwise.
   The text names the two tests but not how they combine.
8. **S5 intervals.** Trend-stationary branch: OLS on the fit and post quarters with trend,
   quarter effects and a post dummy, Newey–West with S = 1.3√T, and fixed-b critical values simulated
   for the design itself (20,000 draws, seed 20261029). Random-walk branch: the mean post deviation
   from the 2019Q4 level plus drift, variance from the long-run variance of the fit window's
   differences over the forecast horizon plus the drift's estimation variance, normal critical
   values. The "does it matter" rule uses the 95% intervals.
9. **Task-diff text processing:** rapidfuzz `default_process` (lower case, non-alphanumerics to
   spaces) before token_set_ratio. rapidfuzz is not installed in the environment; a pure-Python
   token_set_ratio with the same algorithm is used and tested on hand values (question 2).
10. **Comparators** are drawn per update without replacement within a Task Type stratum while it
    lasts (largest-remainder allocation of 2 × the new statements), then with replacement.
11. **Modal label with three different labels** (no mode): the first prompt's label.
12. **Index additions (robustness 14):** Poisson PML of the count of added titles on exposure with
    log of the occupation's December 2019 index titles as offset, robust se.
13. **2009 allocation draws** are combined by Rubin's rules (mean; within plus (1 + 1/D) × between
    variance), then scaled to five years; the gate's p-value is normal.
14. **Lists in config/p2_prereg.yaml marked DRAFT:** abbreviations beyond the seven in the text,
    singular exceptions, the COVID keyword list, the comparator seed, and placeholders for codes
    the layout confirms.

## 6. Every planned analysis: code and test

| Preregistered analysis | Code | Test |
|---|---|---|
| H1 PPML, CR1 by occupation (6.1) | `p2_estimators.ppml_fepois` (record), `ppml_twosample` | test_p2_ppml_gradient; crosscheck fixest |
| H1 permutation p, 999 draws (7) | `permutation_p` | test_p2_randinf |
| H1 level effects by exposure tercile (6.1) | `level_by_tercile` | test_p2_ppml_gradient |
| H1 pre-trend 2009→2019, allocation draws, M̄ = 1, 0.5, 2 widening, wording gate (8) | `Allocator`, `pretrend`, `rr_widen`, `wording_gate` | test_p2_ppml_gradient |
| H2 θ, CR3 by occupation; CR2 reference (6.2) | `within_gap`, `within_gap_pyfixest`; CR2 in R | test_p2_within_gap; crosscheck clubSandwich |
| H2 primary (flagged excluded) and secondary (all statements) samples (4.2, 4.3) | `p2_text.h2_sample` | test_p2_titles |
| Holm over H1–H2; BH for secondary families; labels; position vs ±Δ; MDE (2, 7, 12) | `holm`, `bh`, `label`, `margin_position`, `mde` | test_p2_trend_extrap |
| H3 PPML with software, data and research scientist terms; placebo sets; inversion (6.3) | `ppml_twosample`, `placebo_sets`, `group_ri`, `ri_interval_exact`, `ri_interval_grid` | test_p2_randinf |
| H4a/H4b long difference, aggregated unit, placebo triples, inversion (6.4) | `aggregate_units`, `long_differences`, `h4_fit` (record), `h4_fast`, `donor_triples` | test_p2_randinf |
| H4 placebo date 2013→2019 with 2007→2013 lag (8) | `h4_fit(y0="13", y1="19", lag0="07")` | covered by the H4 tests (same code path) |
| S6 data and research scientists separately (10.6) | `group_ri` and `h4_fit` with a one-occupation group | test_p2_randinf |
| Title rules: normaliser, new title (exact; fuzzy; one index; within code; ACSS; index additions), valid-entry rule, counts (4.1, 9.1–9.3, 9.13–9.14) | `p2_text` | test_p2_titles |
| Index additions on exposure (4.1 e, 9.14) | `additions_on_exposure` | test_p2_randinf |
| COVID-title robustness (6.5, 9.4) | `covid_title`, `count_new_titles(drop_covid=True)` | test_p2_titles |
| Task rules: update events, windows, diff rule, Domain Source, AI-mention flag, comparators (4.2–4.3) | `p2_text` | test_p2_titles |
| Exposure standardisation (5); alternative and placebo exposure measures (5, 8, 9.12) | `standardise`; any exposure column in the H1–H4 functions | test_p2_ppml_gradient |
| S1 new-task generation, panel and cross-section (10.1) | `p2_secondary.s1_panel`, `s1_cross_section` | test_p2_secondary |
| S2 AI-titled write-ins by tercile and software (10.2); flagged statements described (4.2) | `ai_title`, `shares_by`, `clustered_share`, `mean_with_ci` | test_p2_titles, test_p2_secondary |
| S3 new vs existing titles, rated (10.3) | `within_gap` | test_p2_within_gap (estimator only) |
| S4 why a human: shares new vs existing (4.5) | `shares_by`, `share_difference` | test_p2_secondary |
| S5 both branches, pretest, HAC fixed-b, "does it matter" (10.5, 8) | `s5_branches`, `pretest_branch`, `hac_ols`, `fixedb_cv_design`, `pretest_matters` | test_p2_trend_extrap; crosscheck urca |
| S7 shares with SDR replicate weights, change 2019→2024 (10.7) | `sdr_share`, `sdr_change` | test_p2_secondary |
| H1 heterogeneity by wage tercile and degree, BH (10.8) | `h1_by_group` | test_p2_secondary |
| ν by tercile and window (10.9) | `nu_rate` | test_p2_secondary |
| Section 11 translations (J1 by tercile and by above/below-median exposure; H2 percentile; H3 jobs; H4 jobs and dollars) | `j1_jobs`, `h2_shelter`, `h3_jobs`, `h4_dollars` | test_p2_trend_extrap |
| Robustness 7, 8, 9, 10, 11 (Core only; second rater; human labels; no exposure term; tech-share control; May 2024 end point) | filters and arguments of the functions above (`h4_fit(exposure=False, controls=...)`) | test_p2_randinf (no-exposure path) |
| Section 15 looks: Bonferroni α per look | `look_alpha` | test_p2_trend_extrap |
| Rater bookkeeping: modal label, beta score, κ/agreement/Spearman, held-out half, author subsample, determinism digest (4.4, 13.7) | `p2_secondary` | test_p2_secondary (stand-in rater) |

**Planned analyses or steps that still have no code** (so no test):

1. **The rater itself** (4.4, Q8): the pinned open-weight models, the three prompt wordings with
   Eloundou's rubric verbatim, the client, and its timing (seconds per call, section 13's run-time
   estimate). Models are not chosen; the GPU needs the author's confirmation. The same applies to
   the title-level prompt for S3 and the reason prompt for S4.
2. **Rater validation on real held-out occupations** (4.4, 13.7): the statistics are coded; running
   them needs the rater and the Eloundou labels.
3. **Data loaders and the layout check** (0.1 steps 2 and 6): ACS write-in files, index editions,
   O\*NET releases 20.1–31.0 (Task Statements and Emerging Tasks), OEWS (with the 2019 hybrid and
   2000→2010 SOC crosswalk for the H4 placebo date), QCEW, ACS PUMS, CPI. Not written: they would
   need downloads, which this task excludes.
4. **Emerging Tasks "New" as the new-task source** (robustness 6): a loader-side filter; the
   downstream estimator exists.
5. **QCEW NAICS 2017→2022 bridge** (Q12): depends on what QCEW publishes.
6. **H4 tech-industry share control** (6.5, robustness 10): the control enters `h4_fit`; building it
   from OEWS industry files is loader work.
7. **"Who loses" in worker units at pre-shock wages** (11, last item): the S7 shares are coded; the
   conversion to worker units is not.
8. **Figures 1–7** (section 14): presentation; not built (R ggplot2 per docs/figure_style.md).
9. **Guarded runner** `ailabor.analysis.p2_run` and the findings.yaml writer (0.1 step 7, 17).
10. **Shape check** (13.8): needs the layout.
11. **Indeed postings context** and the questionnaire comparison (4.1 threat): descriptive or
    documentation only, no analysis code planned.
12. **Exploratory** items (10.10): exploratory by design; the individual-occupation H4 for
    2021→2025 runs through `h4_fit` with other years.

## 7. Time and memory: measured and projected

Measured on core 16 with single-threaded BLAS (logs/p2_dryrun_timing.log; `timing.json`), 10
replications per part in its costliest setting:

| Part | Scenarios | Replications | Seconds per replication | Setup per scenario (s) | Core-hours |
|---|---|---|---|---|---|
| H1/H3 (large layout, φ = 3; includes 999 permutations, about 2,390 placebo fits, 50 allocation draws) | 36 | 500 | 0.311 | 0.27 | 1.56 |
| H2 | 42 | 500 | 0.0004 | 0.00 | 0.002 |
| H4 (2,000 placebo triples) | 20 | 500 | 0.010 | 0.70 | 0.032 |
| S5 (fixed-b table built once per process, 0.5 s) | 10 | 500 | 0.0018 | 0.52 | 0.004 |
| **Total** | 108 | 54,000 | | | **1.6** |

**Projection for the full dry run:** about 1.6 core-hours; **about 16 minutes (0.27 h) wall on 6
cores** (one process per scenario, longest first). **Peak memory:** 0.25 GB resident per process,
about 1.5 GB for six. The H1 figure assumes every H1 scenario costs as much as the large layout with
φ = 3 (the small layout is cheaper), so it is an upper estimate. The real run on the real layout
will differ with the number of occupations and placebo sets.

## 8. How the author runs it (not run here)

Each scenario is one process (the compute check runs first in each). For example, on core 16:

```
taskset -c 16 python -m ailabor.analysis.p2_dryrun mc --part h1 --scenario h1_large_phi1_b1+0D
P2_CORE=17 taskset -c 17 python -m ailabor.analysis.p2_dryrun mc --part h2 --scenario h2_n300_k0.4_th+0.00
...
python -m ailabor.analysis.p2_dryrun summarize      # writes summary.json here
```

Replications go to data/interim/p2/dryrun (not committed). `report` (one end-to-end pass, run
once, `report_simulated.json`) and `time` were the only commands run.

## 9. Questions for the author

1. **Size band versus replications.** 4–6% with 500 replications is ±1 MCSE; keep 500 and report the
   MCSE, or raise replications (about 2,000 makes the band ±2 MCSE; the whole run would still be
   about 6.4 core-hours)? Raising them changes section 13's number, so it is your call.
2. **rapidfuzz.** The text names rapidfuzz `token_set_ratio`; it is not in the environment. Add it
   as a dependency (needed for speed on the real files), or keep the tested pure-Python port?
3. **Separated placebo sets** in H3 (and single occupations in S6): leave out and count (built), count
   as extreme, or require a minimum number of new titles for donors?
4. **AI-mention plurals.** The whole-word rule misses plurals ("neural networks", "LLMs", "chatbots",
   "large language models") and flags "mL" (millilitres) via the "ml" expansion. The list is frozen
   with the tag, so any change must come before the freeze.
5. **Proposed criteria** for checks 1 (bias as 2 MCSE), 4 (coverage band) and 5 (coverage of the
   matching branch 90–98%; agreement with the planted truth ≥ 80%, and the definition of that truth).
6. **DRAFT lists** in config/p2_prereg.yaml (abbreviations, singular exceptions, COVID keywords, the
   comparator seed) and the S5 pretest combination rule.
