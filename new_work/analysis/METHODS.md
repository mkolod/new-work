# Paper 2 methods as implemented (dry-run stage)

Started at the dry run (2026-10-31); to be completed section by section of
`preregistration/p2_new_work.md` before the freeze. Where this file and the preregistration
differ, the preregistration governs.

Code (under `src/ailabor/analysis/`): `p2_text.py` (title and task rules), `p2_estimators.py`
(H1–H4, S5, Holm/BH, labels, MDE), `p2_secondary.py` (S1, S2, S4, S7, ν, rater bookkeeping),
`p2_sim.py` (simulated layouts), `p2_dryrun.py` (guard, Monte Carlo, summary), `p2_power9.py`
(rule 9 report). Settings: `config/p2_prereg.yaml`. Tests: `tests/unit/test_p2_titles.py`,
`test_p2_dryrun.py`; `tests/estimators/test_p2_ppml_gradient.py`, `test_p2_randinf.py`,
`test_p2_within_gap.py`, `test_p2_trend_extrap.py`, `test_p2_secondary.py`;
`tests/crosscheck/test_p2_fixest.py` (148 tests; all pass).

## Estimators used in the dry run

- **H1/H3 (sections 6.1, 6.3).** Two-sample occupation-effect PPML in its exact binomial-logit
  form (`binom_fit`, `binom_fit_batch`; equal to pyfixest `fepois` and R fixest). Newton's method
  with step-halving whenever a full step would lower the concave log likelihood (bug fix
  2026-10-31; converged fits unchanged). CR1 by occupation (pyfixest's factor). H1: permutation
  test of exposure, 999 draws. H3: the software group's term against placebo sets of the same
  size (all same-major-group triples plus 2,000 random), separated sets left out and counted,
  p = share of placebo |β| ≥ |β̂|, exact inversion of the interval.
- **H2 (6.2).** Within-occupation gap in rated labels, CR3 (pyfixest scaling), t(G − 1).
- **H4 (6.4).** Long difference of the aggregated software unit against 2,000 random donor
  triples, exact inversion.
- **S5 (10.5, 8).** ADF/KPSS pre-test choosing the trend-stationary branch (fixed-b HAC) or the
  random-walk branch; "does it matter" rule of ES 3a(4).
- **Rule 9.** `p2_power9`: power curves (planted cells; exact shift for the randomisation
  intervals; CR1 shift approximation for H1's ½Δ and 1½Δ), label probabilities, type S/M,
  widths in Δ, stress and Holm family power from the stored replications.

## Dry-run results (2026-10-31)

`dryrun/RESULTS.md` (tables with Monte Carlo SEs), `dryrun/summary.json`, `dryrun/power9.json`.
H2 passes (bias 84/84, coverage 83/84). Failures: H1 CR1 coverage in the large layout
(0.918–0.933) and its permutation size there (0.025–0.038); H1's β₁ absorbs a planted software
effect; H3's randomisation test (size 0–3%, power ≈ 0 at Δ, intervals 12–18 Δ) and bias; H4's
bias at employment sd 0.2, over-coverage and under-size (power 0.05–0.07 at Δ); S5's coverage
(0.78–0.87) and classification agreement (0.36–0.70). All go to the author before the freeze.

## After the author's decisions of 2026-11-01 (re-checked 2026-11-02, `dryrun/RECHECK.md`)

- **H1.** The permutation p-value (999 draws) is the p-value of record (label and Holm); the CR1
  interval is reported with its dry-run coverage. No software term: a software effect enters
  β<sub>1</sub> and is disclosed (preregistration 6.1, 7).
- **H3** (`placebo_sets_matched`): placebo sets restricted to sets whose summed 2019 new-title count
  is within a factor 2 of the group's (same-major qualifying sets plus 2,000 random qualifying sets,
  uniform by rejection sampling, `_matched_random_sets`). The 2019 count does not move with
  β<sub>3</sub>, so exact inversion holds (test). Under the proposed power rule (DESIGN.md 10.1) H3
  is **descriptive**: no label, outside the BH family.
- **H4** (`donor_triples_matched`): 2,000 random triples with summed May 2019 employment within a
  factor 2 of the group's. The estimand includes the aggregation term J<sub>g</sub>
  (`p2_sim.h4_aggregation_term`, Gauss–Hermite; algebra in DESIGN.md 10.4); the dry run's truth is
  β<sub>4</sub> + J<sub>g</sub> (`p2_dryrun.truth`, `summarize_part`, `p2_power9.ri_curve(offset=)`).
- **S5** (`s5_branches`): both branches, the pretest and its pick; no headline.
- **Re-check driver** `p2_recheck.py`: replays the first run's streams (exact replay checks), new
  sets from `default_rng([*seed, 1101])`; tests `tests/estimators/test_p2_recheck_estimators.py`,
  `tests/unit/test_p2_recheck.py`. No R counterpart exists for the set selection, so no cross-check
  was added; the fits are the ones already cross-checked against fixest.
