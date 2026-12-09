# Paper 2, H1: why the permutation test over-rejects on the real layout, and what would fix it

**Diagnosis only (2026-11-05). The p-value of record (D-2.8, preregistration section 7) is not
changed; the author decides.** Simulated new-title counts on the real layout (real units, write-in
counts, exposure); no real outcome was read.

## Answer first

The suspected cause is confirmed, with one refinement. The permutation test of record compares
the raw coefficient b̂ with its permutation distribution. Permuting E spreads exposure evenly over
all 511 occupations. But the coefficient's precision comes from the occupations with many
write-ins, and among those E varies less than across all occupations. The top fifth of
occupations by write-ins carries 73% of the information. The low-write-in fifth has mean E −0.42,
against about +0.1 at the top. So the permutation distribution is too narrow.
Its width can be predicted from the layout alone: the unweighted variance of E (1.056) over the
information-weighted variance (0.809) gives a standard-deviation ratio of 1.14 (large layout) and
1.12 (small). The Monte Carlo ratio of the true sd of b̂ to the median permutation sd is
1.14, 1.11, 1.11 and 1.08 in the four cells. The same formula predicts the stand-in layout's
conservative size (ratio 0.93, size 3.5%; the first dry run measured 2.5–3.8%).

Other suspects, checked:
- **Few effective clusters and leverage:** partly to blame. This is why CR1 also runs a little
  hot (5.1–6.4% in the clean cells). The Bell–McCaffrey degrees of freedom are only 42–57, although
  180–360 occupations enter.
- **Not to blame:** overdispersion (the same pattern at φ 1 and φ 3), bias at the null (mean
  b̂ within 0.007 of 0), and the k ≤ n cap.
- **The 20-cell size range of record mixes in leakage cells.** In the four β<sub>3</sub> = +1
  cells, H1's target is not 0. The omitted software effect moves β̂<sub>1</sub> by +0.030 to
  +0.038 (the disclosed leakage of D-2.9). Every test rejects 5–9% there.

**Recommendation:** make the **studentised permutation test** H1's p-value of record. It uses the
same 999 permutations of E, but compares |t| = |b̂|/se<sub>CR1</sub> with |t*|. Results:
- size 3.8–5.9% over the 16 null cells without leakage (15 of 16 in the 4–6% band);
- inverted-interval coverage 0.935–0.958 (16 of 16 in 93–97%);
- run time the same as the record (0.25 s per real-data p-value).

It keeps the design-based reading that D-2.8 chose. It is exact under the sharp null when units
are exchangeable. It is asymptotically valid when they are not: DiCiccio and Romano 2017; Janssen
1997; Chung and Romano 2013. **Alternative:** CR2 with Bell–McCaffrey df, or the restricted wild
score bootstrap (Webb weights). They perform the same and are model-based.

## 1. Mechanism (layout quantities only; `p2_permdiag layout`, permdiag/layout_diagnosis.json)

For a weighted estimator with efficient weights w<sub>o</sub> (here
w<sub>o</sub> = E[K<sub>o</sub>] p<sub>o</sub>(1 − p<sub>o</sub>)), the sampling variance of b̂ is
about 1/Σ w<sub>o</sub>(E<sub>o</sub> − Ē<sub>w</sub>)². A random permutation replaces E by draws
from the whole pool, with expected variance about 1/(Σ w<sub>o</sub> · Var(E)). Their ratio is

```math
\frac{\mathrm{sd}_{\text{true}}}{\mathrm{sd}_{\text{perm}}} \approx \sqrt{\frac{\mathrm{Var}(E)}{\mathrm{Var}_w(E)}}, \qquad \text{size} \approx 2\,\Phi\!\left(-1.96\,\frac{\mathrm{sd}_{\text{perm}}}{\mathrm{sd}_{\text{true}}}\right)
```

| Layout | Spearman(E, n) | Var(E) | Var<sub>w</sub>(E) | Predicted ratio | Predicted size | Monte Carlo ratio | Measured size (record) |
|---|---|---|---|---|---|---|---|
| Real, large | 0.16 | 1.056 | 0.809 | 1.143 | 8.6% | 1.142 (φ 1), 1.112 (φ 3) | 9.2%, 8.3% |
| Real, small | 0.16 | 1.056 | 0.848 | 1.116 | 7.9% | 1.114 (φ 1), 1.078 (φ 3) | 7.7%, 7.5% |
| Stand-in, large | −0.05 | 0.982 | 1.134 | 0.931 | 3.5% | — | 2.5–3.8% (first dry run) |
| Stand-in, small | 0.01 | 1.022 | 1.005 | 1.008 | 5.2% | — | — |

On the real layout, by write-in quintile (lowest to highest):
- mean E: −0.42, −0.04, −0.07, +0.11, +0.08;
- sd of E: 1.02, 1.05, 1.06, 0.95, 0.95;
- share of the information: 1%, 4%, 6%, 16%, 73%.

The Spearman correlation of 0.16 is the visible sign, but the operative quantity is the gap
between the weighted and the unweighted variance of E. That gap depends on the real new-title
rates (through w), which are unknown before the run. So the record's error on the real data
cannot be predicted from the layout alone, and a size-robust statistic is preferable to a
correction factor. Stratifying the permutation by write-in counts helps only partly. Information
is still uneven within strata (the top decile dominates), and the predicted ratio within quintiles
is 1.07 (large) and 1.05 (small).

## 2. Design of the check

- **Code:** `ailabor.analysis.p2_permdiag` (tests: tests/estimators/test_p2_permdiag.py, 5
  tests, plus the H1 fit-equality test).
- **Model:** H1's binomial-logit form of two-sample PPML, as `ppml_twosample`.
- **Scenarios:** per cell (large or small totals × φ 1 or 3):
  - the five β<sub>1</sub> = 0 cells of the dry run (β<sub>3</sub> 0, ±Δ, ±1);
  - β<sub>1</sub> = ±Δ;
  - β<sub>1</sub> = ±MDE of record (0.097, 0.164, 0.194, 0.332).
- **Replications:** 2,000 at β<sub>3</sub> ∈ {0, ±1}, 1,000 otherwise; 36 scenarios, 56,000
  replications.
- **Replay check:** the dry-run cells are **replayed on the dry run's own streams**: same outcomes
  and the record's same 999 permutations. In every replayed replication, b̂<sub>1</sub> equals the
  stored value to 3e-16 and the permutation p-value is identical. The ±MDE cells use new streams.
- **Coverage** is the share of replications in which the test does **not** reject at the true
  β<sub>1</sub> (the inverted interval's coverage). For the permutation tests, the offset is
  shifted by β<sub>1</sub>E and the permuted E is the regressor.
- **Power** is rejection of β<sub>1</sub> = 0.

Candidates, all two-sided at 5%:

| Label | Test |
|---|---|
| perm | the record: \|b̂\| against \|b̂*\|, E permuted over all units |
| perm_t | same permutations, studentised by the CR1 se of each fit |
| sperm10, sperm5 | E permuted within deciles / quintiles of n<sub>19</sub> + n<sub>24</sub> (design strata); unstudentised |
| sperm10_t, sperm5_t | the same, studentised |
| cr1 | CR1 Wald, normal (shown beside the record now) |
| cr2_bm | CR2 (HC2 on the working regression) with Bell–McCaffrey df |
| cr3 | CR3 (HC3), t with G − 1 df |
| score | robust score (LM) test from the restricted fit, normal |
| wild | restricted wild score bootstrap (Kline–Santos 2012), Webb six-point weights, 999 draws, studentised |

- **Compute:** cores 0, 1, 5, 6, 7, 8 (taskset), tmux, 17:18–18:47, **1.5 h wall, about 9 core-hours**.
  The estimate was 10.7 core-hours.
- **Memory:** MemAvailable stayed above 82 GB.
- **Logs:** logs/p2_permdiag*.log.
- **Outputs:** replications in data/interim/p2/permdiag/; summary in
  dryrun/permdiag/summary.json.

## 3. Results

MCSE of a rate near 5% at 2,000 replications: 0.005; at 1,000: 0.007. Near 0.80 at 1,000: 0.013.

**Size at β<sub>1</sub> = β<sub>3</sub> = 0** (cells: large φ 1 / large φ 3 / small φ 1 / small
φ 3), with the range and band count over the **16 null cells without leakage** (β<sub>3</sub> ∈
{0, ±Δ, −1}), and the leakage cells (β<sub>3</sub> = +1, target ≠ 0):

| Test | Clean cells | 16 null cells | In 4–6% | β<sub>3</sub> = +1 (leakage) |
|---|---|---|---|---|
| perm (record) | 0.092 / 0.083 / 0.077 / 0.075 | 0.065–0.100 | 0/16 | 0.074–0.107 |
| **perm_t** | **0.053 / 0.043 / 0.048 / 0.049** | **0.038–0.059** | **15/16** | 0.050–0.089 |
| sperm10 | 0.066 / 0.064 / 0.059 / 0.057 | 0.046–0.081 | 6/16 | 0.062–0.084 |
| sperm10_t | 0.055 / 0.042 / 0.048 / 0.049 | 0.039–0.059 | 15/16 | 0.049–0.089 |
| sperm5 | 0.073 / 0.067 / 0.062 / 0.060 | 0.052–0.084 | 2/16 | 0.064–0.086 |
| sperm5_t | 0.054 / 0.043 / 0.048 / 0.049 | 0.036–0.059 | 15/16 | 0.049–0.087 |
| cr1 | 0.064 / 0.051 / 0.058 / 0.060 | 0.045–0.070 | 8/16 | 0.061–0.094 |
| cr2_bm | 0.055 / 0.042 / 0.050 / 0.051 | 0.036–0.058 | 15/16 | 0.052–0.083 |
| cr3 | 0.057 / 0.044 / 0.051 / 0.051 | 0.036–0.059 | 15/16 | 0.052–0.084 |
| score | 0.053 / 0.045 / 0.051 / 0.051 | 0.040–0.063 | 15/16 | 0.054–0.081 |
| wild | 0.055 / 0.043 / 0.051 / 0.053 | 0.042–0.063 | 14/16 | 0.056–0.089 |

The misses of the studentised tests and CR2/CR3 are on the low side: 0.036–0.039, in small φ 1,
β<sub>3</sub> = −Δ. The misses of score and wild are on the high side: 0.063 at large φ 3,
β<sub>3</sub> = +Δ.

**Power** at +Δ/−Δ and at +MDE/−MDE (cells as above; 1,000 replications each):

| Test | ±Δ: large φ1 / large φ3 / small φ1 / small φ3 | ±MDE: same cells |
|---|---|---|
| perm (record) | 1.00/1.00, 0.97/0.97, 0.91/0.91, 0.51/0.51 | 0.81/0.81, 0.83/0.83, 0.84/0.83, 0.83/0.83 |
| **perm_t** | 1.00/1.00, 0.93/0.94, 0.87/0.86, 0.42/0.42 | 0.73/0.73, 0.73/0.73, 0.77/0.76, 0.75/0.75 |
| sperm10 | 1.00/1.00, 0.96/0.96, 0.89/0.87, 0.46/0.46 | 0.78/0.78, 0.80/0.79, 0.81/0.80, 0.80/0.80 |
| sperm10_t | 1.00/1.00, 0.93/0.94, 0.87/0.87, 0.42/0.43 | 0.73/0.74, 0.73/0.74, 0.78/0.76, 0.74/0.75 |
| sperm5_t | 1.00/1.00, 0.93/0.95, 0.87/0.87, 0.42/0.43 | 0.73/0.73, 0.72/0.74, 0.78/0.76, 0.75/0.75 |
| cr1 | 1.00/1.00, 0.94/0.95, 0.89/0.88, 0.46/0.46 | 0.76/0.76, 0.75/0.76, 0.80/0.79, 0.79/0.78 |
| cr2_bm | 1.00/1.00, 0.93/0.94, 0.87/0.87, 0.42/0.43 | 0.73/0.74, 0.73/0.75, 0.78/0.76, 0.75/0.76 |
| cr3 | 1.00/1.00, 0.93/0.94, 0.88/0.87, 0.42/0.43 | 0.73/0.75, 0.73/0.75, 0.79/0.77, 0.75/0.76 |
| score | 1.00/1.00, 0.94/0.94, 0.87/0.88, 0.44/0.45 | 0.74/0.74, 0.74/0.75, 0.78/0.77, 0.78/0.78 |
| wild | 1.00/1.00, 0.94/0.95, 0.88/0.87, 0.44/0.46 | 0.74/0.75, 0.74/0.75, 0.79/0.77, 0.78/0.79 |

The record's higher power is the other side of its over-rejection.

The size-correct tests have power 0.72–0.79 at the MDE of record, not 0.80, for two reasons:
- That MDE is 2.80 × mean CR1 se, while the true sd of b̂ is up to 2% larger.
- β̂<sub>1</sub> is attenuated by about 3% at planted effects (the k ≤ n cap; the dry run's
  reported bias).

If the p-value of record changes, the MDE stated in section 12 should be recomputed for the
chosen test. For example, take the β<sub>1</sub> where power reaches 0.80 on this grid. With
studentised tests, that is about 1.08–1.10 × the current MDE (linear in the normal
approximation: (1.96 + 0.84)/(1.96 + 0.61)).

**95% coverage of the inverted interval**, over the 16 cells with β<sub>1</sub> ≠ 0 (band
93–97%):

| Test | perm | perm_t | sperm10 | sperm10_t | sperm5 | sperm5_t | cr1 | cr2_bm | cr3 | score | wild |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Range | 0.900–0.935 | 0.935–0.958 | 0.923–0.951 | 0.938–0.961 | 0.920–0.947 | 0.936–0.959 | 0.928–0.950 | 0.936–0.955 | 0.936–0.955 | 0.936–0.957 | 0.936–0.958 |
| In band | 1/16 | 16/16 | 14/16 | 16/16 | 8/16 | 16/16 | 15/16 | 16/16 | 16/16 | 16/16 | 16/16 |

**Run time per p-value**, on the real layout (large φ 3, about 310 occupations kept, core 0):

| Test | Time |
|---|---|
| perm (record) | 0.25 s |
| perm_t | 0.25 s (the same 999 fits plus their se) |
| sperm10, sperm10_t | 0.30 s |
| cr1, cr2_bm, cr3 | 1.3 ms |
| score and wild (999 draws) | 2 ms |

An inverted interval for a permutation test needs a grid of about 20–40 points: 5–10 s for the
real data. Coverage here was measured at the true value instead.

## 4. Recommendation and alternatives (for the author)

1. **Recommended: studentised permutation of E over all occupations (perm_t)** as H1's p-value
   of record. CR1 interval reported as now, with its measured coverage (0.928–0.950 here).
   Optionally, the inverted perm_t interval as well.
   - Same draws and cost as the record; same design-based reading (ES).
   - Size 3.8–5.9%, coverage 16/16.
   - Robust to the information–exposure dependence, which the real new-title rates will set.
   - Studentising is the standard repair for a permutation test of a regression coefficient
     under heteroskedasticity: Janssen 1997; Chung and Romano 2013; DiCiccio and Romano 2017.
     Young (2019, QJE) makes the same recommendation for randomisation inference in applied
     work.
   - Costs power against the record at ±Δ (0.93 against 0.97 at large φ 3), but the record's
     extra power is not real.
2. **Alternative A: CR2 with Bell–McCaffrey df** (Bell and McCaffrey 2002; Imbens and Kolesár
   2016; Pustejovsky and Tipton 2018).
   - The same size and coverage, analytic, 1 ms; it also reports the small effective df (42–57).
   - Model-based rather than design-based. clubSandwich gives an R reference for glm objects but
     is not installed (R/ install would be logged in docs/uninstall.md). pyfixest's fepois has
     no CR2.
3. **Alternative B: restricted wild score bootstrap with Webb weights** (Kline and Santos 2012;
   Webb 2023; MacKinnon and Webb 2017).
   - Size 4.2–6.3% (14/16), coverage 16/16, 2 ms.
   - Slightly hotter than A in one cell; needs a seed.
4. **Not recommended:**
   - Unstudentised stratified permutation: deciles 6/16 in band, quintiles 2/16. It only
     shrinks the gap, for the reason in section 1.
   - CR1 normal as the p-value of record: 8/16 in band, up to 7.0%.
   - Studentised stratified permutation gives nothing over perm_t: 15/16 in band either way.
5. **Keep and disclose.** The record's size would be stated as 7.5–9.2% in the clean cells, and
   the real-data size is not knowable in advance (section 1).

Separately from the choice, the dry run's size range "6.95–10.7% over 20 null cells" includes
the four β<sub>3</sub> = +1 cells. There, H1's target is +0.030 to +0.038, not 0 (the disclosed
leakage of D-2.9). Every test, the record included, rejects 5–11% there. The author may want the
size criterion stated over the 16 cells without leakage.

References: Bell and McCaffrey (2002, Survey Methodology); Chung and Romano (2013, Annals of
Statistics); DiCiccio and Romano (2017, JASA); Imbens and Kolesár (2016, REStat); Janssen (1997,
Statistics and Probability Letters); Kline and Santos (2012, Journal of Econometric Methods);
MacKinnon and Webb (2017, Journal of Applied Econometrics); Pustejovsky and Tipton (2018, JBES);
Webb (2023, Canadian Journal of Economics); Young (2019, QJE).
