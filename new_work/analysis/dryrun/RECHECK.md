# Paper 2 dry run: re-checks after the author's decisions of 2026-11-01 (simulated data only, 2026-11-02)

Rules, criteria and fallbacks were written into DESIGN.md section 10 and committed (51d3343) before
any re-check ran. The code was committed with its tests (077a5b8) before the run. Files:
`recheck.json` (`p2_recheck summarize`); the corrected first-run numbers are in `summary.json` and
`power9.json`. Replications: `data/interim/p2/recheck/rc_*.parquet`, copied to the main checkout's
`data/interim/p2/recheck/`. No Paper 2 file was read. Only one candidate per item was tried
(factor-2 windows), and it was not varied.

**Run.** 56 scenarios (36 H1/H3, 20 H4) × 2,000 replications on cores 15–19, one process per core,
tmux; 08:28–10:02, **1.57 h wall, 7.5 core-hours**, 0.30 GB peak a process; MemAvailable stayed
above 73 GB. Log: `~/ai-labor-program/logs/p2_recheck.log`, `p2_recheck_sched_20261102.log`.

**Replay.** Every replication replayed the first run's stream. For all 112,000 replications the
re-computed β̂<sub>1</sub>, β̂<sub>3</sub>, K<sub>19</sub>, K<sub>24</sub>, K<sub>soft</sub> (H1) and
β̂<sub>4</sub>, p<sub>4</sub>, 95% interval (H4) equal the stored first-run values exactly. For the
first 10 replications of each H1 scenario, the original H3 p-value, interval and β̂<sub>pre</sub>
were also equal. No mismatch occurred. The matched-set fit of β̂<sub>3</sub> equals the first
run's estimate to 5e-15.

MCSE of a rate near 5% or 95% at 2,000 replications: 0.0049 (the size band is about ±2 MCSE).

## 1. H4 truth: the reporting correction (decision 2c; DESIGN 10.4)

The first run's truth for H4 was wrong for the estimand. The aggregated unit's target is
β<sub>4</sub> + J<sub>g</sub>, not β<sub>4</sub>; the algebra is in DESIGN.md 10.4. J<sub>g</sub>
(Gauss–Hermite, from the layout only): employment sd 0.10: 0.0051; sd 0.20: **0.0434** (noise part
0.0150, heterogeneity part 0.0304); wages sd 0.05: 0.0025; sd 0.10: 0.0089. The first run's
unexplained employment sd 0.2 bias (+0.036 to +0.044) is this term. Recomputed from the stored
replications with no new draws (original donor triples):

| Scenario | J<sub>g</sub> | Bias before (MCSE) | Bias after | 95% coverage before | after |
|---|---|---|---|---|---|
| `h4_emp_sd0.1_b+0D` | 0.0051 | +0.0055 (0.0021) FAIL | +0.0004 pass | 0.9735 FAIL | 0.9725 FAIL |
| `h4_emp_sd0.1_b+1D` | 0.0051 | +0.0046 (0.0020) FAIL | −0.0005 pass | 0.9760 FAIL | 0.9765 FAIL |
| `h4_emp_sd0.1_b+2D` | 0.0051 | +0.0035 (0.0020) pass | −0.0016 pass | 0.9770 FAIL | 0.9760 FAIL |
| `h4_emp_sd0.1_b-1D` | 0.0051 | +0.0063 (0.0020) FAIL | +0.0013 pass | 0.9745 FAIL | 0.9755 FAIL |
| `h4_emp_sd0.1_b-2D` | 0.0051 | +0.0033 (0.0020) pass | −0.0018 pass | 0.9770 FAIL | 0.9780 FAIL |
| `h4_emp_sd0.2_b+0D` | 0.0434 | +0.0417 (0.0042) FAIL | −0.0017 pass | 0.9645 pass | 0.9725 FAIL |
| `h4_emp_sd0.2_b+1D` | 0.0434 | +0.0436 (0.0041) FAIL | +0.0003 pass | 0.9705 FAIL | 0.9770 FAIL |
| `h4_emp_sd0.2_b+2D` | 0.0434 | +0.0363 (0.0041) FAIL | −0.0070 pass | 0.9765 FAIL | 0.9795 FAIL |
| `h4_emp_sd0.2_b-1D` | 0.0434 | +0.0367 (0.0041) FAIL | −0.0067 pass | 0.9755 FAIL | 0.9800 FAIL |
| `h4_emp_sd0.2_b-2D` | 0.0434 | +0.0413 (0.0041) FAIL | −0.0020 pass | 0.9705 FAIL | 0.9745 FAIL |
| `h4_wage_sd0.05_b+0D` | 0.0025 | +0.0020 (0.0011) pass | −0.0005 pass | 0.9660 pass | 0.9680 pass |
| `h4_wage_sd0.05_b+1D` | 0.0025 | +0.0021 (0.0011) pass | −0.0004 pass | 0.9700 pass | 0.9715 FAIL |
| `h4_wage_sd0.05_b+2D` | 0.0025 | +0.0029 (0.0011) FAIL | +0.0005 pass | 0.9645 pass | 0.9700 pass |
| `h4_wage_sd0.05_b-1D` | 0.0025 | +0.0026 (0.0011) FAIL | +0.0002 pass | 0.9685 pass | 0.9690 pass |
| `h4_wage_sd0.05_b-2D` | 0.0025 | +0.0013 (0.0010) pass | −0.0011 pass | 0.9675 pass | 0.9670 pass |
| `h4_wage_sd0.1_b+0D` | 0.0089 | +0.0041 (0.0020) FAIL | −0.0048 FAIL | 0.9820 FAIL | 0.9825 FAIL |
| `h4_wage_sd0.1_b+1D` | 0.0089 | +0.0127 (0.0020) FAIL | +0.0038 pass | 0.9735 FAIL | 0.9765 FAIL |
| `h4_wage_sd0.1_b+2D` | 0.0089 | +0.0085 (0.0020) FAIL | −0.0004 pass | 0.9790 FAIL | 0.9800 FAIL |
| `h4_wage_sd0.1_b-1D` | 0.0089 | +0.0077 (0.0020) FAIL | −0.0012 pass | 0.9815 FAIL | 0.9825 FAIL |
| `h4_wage_sd0.1_b-2D` | 0.0089 | +0.0097 (0.0020) FAIL | +0.0008 pass | 0.9795 FAIL | 0.9835 FAIL |

Totals: bias 5/20 → **19/20** pass; coverage 6/20 → **4/20** pass (over-coverage remains: the
original triples are too dispersed). Size (rejection when the estimand is 0, exact shift; MCSE
about 0.004): emp sd 0.1 0.0265 → 0.0275; sd 0.2 0.0355 → 0.0275; wages sd 0.05 0.034 → 0.032;
sd 0.1 0.018 → 0.0175; all still below 4%. Rule 9 H4 power at 0 / ±½Δ / ±Δ / ±1½Δ / ±2Δ (before →
after, + then −): emp sd 0.1 0.026/0.037,0.029/0.060,0.050/0.097,0.073/0.144,0.122 →
0.028/0.032,0.032/0.056,0.053/0.087,0.079/0.135,0.130; emp sd 0.2 0.035/0.038,0.030/0.046,0.030/
0.059,0.034/0.075,0.042 → 0.028/0.032,0.032/0.036,0.039/0.041,0.042/0.050,0.051; wages sd 0.05
0.034/0.038,0.040/0.065,0.067/0.118,0.107/0.189,0.170 → 0.032/0.037,0.045/0.058,0.072/0.109,0.115/
0.172,0.180; wages sd 0.1 0.018/0.021,0.019/0.027,0.023/0.041,0.034/0.053,0.047 → 0.018/0.021,
0.021/0.025,0.028/0.031,0.041/0.043,0.056. Equivalence label at 0: 0.000 before and after. Type M
at +Δ: 4.68 → 4.62, 9.21 → 8.74, 4.05 → 4.08, 7.70 → 7.60. Widths and estimates are unchanged.
Every other number in summary.json and power9.json is unchanged (checked by comparison).

## 2. H3 with count-matched placebo sets (decision 1a; DESIGN 10.3)

Window: summed 2019 new-title count within a factor 2 of the group's. Sets per replication (median):
about 2,020 (large φ 1), 2,010 (large φ 3), 1,940 (small φ 1), 1,610 (small φ 3) after separated
sets (median 0, 8, 85, 430 left out); 15–36 of them from the same major group. In a few small-layout
replications the group itself separated (β̂<sub>3</sub> NaN, 0.3–10.6%), as in the first run.

| Check (criterion, unchanged) | First run | Re-check | Verdict |
|---|---|---|---|
| Bias of β̂<sub>3</sub> (≤ 2 MCSE; estimator unchanged) | 16/36 | 16/36 (same estimates) | **FAILED** (20 of 36) |
| 95% RI coverage (93–97%) | 6/36; large layout 1.000 | 6/36; large 0.989–0.999, small 0.950–0.997 | **FAILED** (30 of 36, over-coverage) |
| Size at β<sub>3</sub> = 0, b1+0D cells (4–6%) | 0.000, 0.000, 0.009, 0.032 | 0.007, 0.0055, 0.0125, 0.0305 (MCSE 0.002–0.004) | **FAILED** (4 of 4, under-sized) |
| Size, all 20 β<sub>3</sub> = 0 cells | — | 0.0015–0.0475; 2 of 20 in band (small φ 3, β<sub>1</sub> −Δ, −2Δ) | **FAILED** |
| **Power rule (10.1): ≥ 0.80 at ±1.1, large φ 1 and φ 3** | φ 1 0.141/0.131; φ 3 0.024/0.011 | **φ 1 0.974/0.920 (MCSE 0.004/0.006); φ 3 0.157/0.271 (0.008/0.010)** | **unusable** (φ 3 fails) |
| Planted β<sub>3</sub> = +1 / −1 rejection (check) | — | large φ 1 0.968/0.838; φ 3 0.076/0.237; small φ 1 0.149/0.279; small φ 3 0.133/0.132 | reported |

Rule 9 (re-check): power at 0 / ±½Δ / ±Δ / ±1½Δ / ±2Δ, large φ 1: 0.007 / 0.005, 0.021 / 0.006,
0.054 / 0.030, 0.109 / 0.124, 0.212; at 3, 4, 6, 8Δ: 0.51, 0.86, 1.00, 1.00 (MDE ≈ 3.8Δ, linear interpolation on the grid). Large
φ 3: 0.005 / … / 0.000, 0.048 at ±2Δ; 6Δ 0.41, 8Δ 0.86 (MDE ≈ 7.7Δ). Small φ 1: 8Δ 0.79; small φ 3:
12Δ 0.73. Label at 0: "inconclusive" 0.97–0.99, "no difference of practical size" 0.000 in every
cell (the 90% interval is never inside ±Δ). Median 95% width: 5.9, 13.2, 12.9, 18.5 Δ (first run
11.9, 16.9, 13.0, 18.0); 90% width 4.7, 10.0, 10.4, 15.6 Δ. Type M at +Δ among detections: 3.2
(large φ 1), 7.2 and 8.7 (small).

**Fallback triggered (fixed before the run): H3 becomes descriptive.** Matching helped a lot in the
large Poisson cell (power at the provisional MDE from 0.14 to 0.97) but not under overdispersion
φ = 3, which the rule requires.

## 3. H4 with size-matched donor triples (decision 2b; DESIGN 10.5), truth β<sub>4</sub> + J<sub>g</sub>

Window: summed May 2019 employment within a factor 2 of the group's 1,706,910; 2,000 triples found
in every replication. Placebo distributions' mean (the triples' own aggregation terms): +0.009,
+0.033 (employment), +0.002, +0.009 (wages); sd 0.091, 0.180, 0.047, 0.092.

| Check (criterion, unchanged) | First run, corrected truth | Re-check | Verdict |
|---|---|---|---|
| Bias (≤ 2 MCSE) | 19/20 | 19/20 (miss: wages sd 0.1, β = 0: −0.0048, MCSE 0.0020, 2.4 MCSE) | **FAILED** (1 of 20) |
| 95% coverage (93–97%) | 4/20 (0.968–0.984) | **20/20** (0.938–0.956) | pass |
| Size at estimand 0 (4–6%) | 0.0275, 0.0275, 0.032, 0.0175 | 0.053, **0.0615**, 0.058, 0.044 (MCSE 0.005, 0.0054, 0.0052, 0.0046) | **FAILED** (1 of 4: emp sd 0.2 by 0.0015, 0.3 MCSE) |
| **Power rule (10.1)** H4a: ±0.3 at sd 0.10, ±0.6 at sd 0.20 | 0.851/0.847; 0.826/0.837 | **0.904/0.898; 0.890/0.901** (MCSE ≤ 0.007) | **usable** |
| **Power rule (10.1)** H4b: ±0.15 at sd 0.05, ±0.30 at sd 0.10 | 0.823/0.835; 0.829/0.853 | **0.879/0.891; 0.886/0.912** | **usable** |

Rule 9 (re-check), power at 0 / ±½Δ / ±Δ / ±1½Δ / ±2Δ: emp sd 0.1 0.053 / 0.062, 0.060 / 0.091,
0.088 / 0.129, 0.137 / 0.191, 0.195 (4Δ 0.57, 6Δ 0.90; MDE ≈ 5.4Δ); emp sd 0.2 0.061 / … / 0.097,
0.100 (8Δ 0.58, 12Δ 0.89; MDE ≈ 10.9Δ); wages sd 0.05 0.058 / … / 0.245, 0.256 (4Δ 0.72, 6Δ 0.96;
MDE ≈ 4.7Δ); wages sd 0.1 0.044 / … / 0.083, 0.104 (8Δ 0.73, 12Δ 0.97; MDE ≈ 9.2Δ). Label at 0:
"no difference of practical size" 0.000 in every cell. Median 95% width 7.2, 14.3, 6.1, 12.1 Δ
(first run 8.1, 16.7, 7.0, 14.0). Type M at +Δ: 4.2, 7.7, 3.6, 6.6.

**No fallback triggered:** H4a and H4b keep their labels (secondary, BH). Note that the power rule
would also have been met with the original triples once the truth is corrected (0.82–0.85), so the
rule as proposed did not need the matching; the matching fixed coverage and size instead. The one
size miss (0.0615 against 0.06) and one bias miss (2.4 MCSE in 20 cells, about what chance gives)
go to the author; nothing else was tried.

## Plain reading (no verdicts)

H4's earlier bias was the simulation's truth, not the estimator; with size-matched triples the test
now holds coverage and is close to nominal size, with an MDE of about 5–11 Δ. H3 with count-matched
sets works only without overdispersion; at φ = 3 its MDE is about 8Δ and its size under 1%, so under
the pre-set rule it is descriptive.

## Author decisions on the re-check (2026-11-02, PR #121)

All four items decided as recommended: the power rule (≥ 0.80 for both signs at section 12's MDEs)
and the factor-2 windows confirmed; H4's size cell 0.0615 and its bias cell at 2.4 MCSE accepted and
disclosed; H4's estimand kept with J<sub>g</sub> disclosed. H3 is therefore descriptive and H4a and
H4b keep their secondary labels (BH). Nothing remains open on the dry run.
