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

## Real data: loaders, layout and runner (2026-11-05, before the freeze)

- **Ingest** (`src/ailabor/ingest/p2.py`; sources `p2_*` in config/sources.yaml): ACS write-in
  samples 2009/2019/2024, index editions 2002–2022, Census code lists and crosswalks, the 2018
  PUMS occupation code list, ACS questionnaires, O\*NET 20.1–31.0 and the O\*NET-SOC 2010→2019
  crosswalk, QCEW US000 2010Q1–2026Q1, ACS PUMS 2019 and 2024. OEWS: manual (bls.gov refuses
  scripts); `python -m ailabor.ingest.p2 record-manual` logs the author's files.
- **Layout check** (`p2_layout.py`): prints only what section 0.1 step 2 allows; output in
  `analysis/layout/` (LAYOUT.md summarises it). Tests: `tests/unit/test_p2_prefreeze.py`
  (synthetic files: titles and task text never appear in the output).
- **Loaders** (`p2_load.py`): H1 unit = 2018 PUMS occupation code (full Census codes summed into
  their combined cell, from the PUMS list's "Combines:" rows); exposure on units (Eloundou human
  beta, OEWS May 2021 weights, Paper 3's group means; OEWS aggregates split equally over the empty
  cells of their broad group); 2009 Census 2002 codes → 2010 (crosswalk plus "OccCodeChanges") →
  2018 → PUMS, allocation shares from 2019 ACS PUMS employment in the run; O\*NET releases with
  the 2010→2019 taxonomy crosswalk applied before 25.1; QCEW employment = mean of the three
  monthly levels (a choice listed for the author); PUMS employed persons (ESR 1, 2, 4, 5). Text
  loaders (write-ins, index titles, task statements) refuse before the prereg-p2-v1 tag.
- **Analysis** (`p2_analysis.py`): stage 1 title counts for every rule of 4.1; stage 2 H2 items
  (new incumbent post-window tasks outside the rater-validation half, comparators, AI-mention
  counts logged before rating, a blinded item file); stage 3 all estimates. H4 (OEWS), S5 and S7
  are assembled (2026-11-07), and `secondary_all` (module `p2_assembly.py`) runs S1–S4, H1
  heterogeneity (10.8), robustness 5–9 and 12, the placebo treatments (8), the non-incumbent
  statements (4.2), the S1–S3 and exposure-measure BH families and section 11. The items stage
  writes four rater sets (h2, noninc, r6, s3), each a key and a blinded file; the rater writes
  ratings/<set>_<kind>_<role>.parquet. Exposure measures on PUMS cells: `p2_load.soc_scores_2018`
  (2010-SOC measures through the BLS SOC crosswalk, unweighted mean), `rti_pums`. Tests:
  tests/estimators/test_p2_assembly_estimators.py, tests/unit/test_p2_secondary_all.py.
- **Robustness 10** (`p2_load.tech_share`, `p2_analysis.h4_tech_control`; author decision
  2026-11-07): each H4 unit's May 2019 employment share in NAICS 5112, 5182 and 5415 (OEWS May
  2019 nat4d) over its May 2019 all-industry employment, a covariate in the long difference
  (`p2_estimators.h4_fit(controls=)`); aggregated units take the May 2019 employment-weighted mean,
  which is the pooled share; unreleased cells ('**', 25 at the dry run) count as 0. Tests:
  tests/estimators/test_p2_tech_control.py (planted share effect: the controlled β<sub>4</sub>
  recovers the planted group effect, the uncontrolled one does not).
- **S5** (`p2_load.qcew_long`, `p2_analysis.s5_series`, `analyse_s5`): private (own 5) quarterly
  log employment (mean of the monthly levels) and log real average weekly wage (CPI-U NSA
  quarterly mean); 5415 with both pretest branches; NAICS 54 excluding 5415 (employment
  difference, wage from total wages / employment / 13) as the comparison; software publishers and
  518 as pre/post-2022 series (Q12, never spliced). Each branch gets a p-value (fixed-b from the
  same null draws as its interval; normal for the random walk); BH at 10% over {5415 employment,
  5415 wages} within each branch. Tests: tests/unit/test_p2_s5_s7_assembly.py.
- **S7** (`p2_analysis.s7_frame`, `analyse_s7`, `sdr_total`): employed persons, the software
  group and the top exposure tercile (cut from the H1 units, applied to every PUMS code with
  exposure); shares of age (22–29, 30–44, 45–64, other), education (SCHL), sex, race and
  Hispanic origin and census division in 2019 and 2024 and their change, and weighted employment,
  all with SDR variances (80 replicates).
- **Assembly dry run** (`p2_assembly_dry.py`; dryrun/assembly_real_layout.json): keys and shapes
  of the real QCEW, PUMS and OEWS industry inputs, no estimate; guards checked.
- **Figures** (`p2_figures.py`, figures/make_figures.R): tidy files for the seven displays of
  section 14 and the R script; before the tag only on simulated results produced by the real
  analysis functions (tests/unit/test_p2_figures.py).
- **Rater** (`p2_rater.py`, rater/prompts.yaml, rater/pins.json): OpenAI-compatible client, blind
  prompts, modal label, checkpoints, ledger of runs, determinism rerun, agreement statistics;
  GPU subcommands refuse without the author's confirmation; CPU smoke test against a fake
  endpoint (tests/unit/test_p2_rater.py).
- **Shape check (13.8)** `p2_analysis.shape_check` and **real-layout precision and timing**
  `p2_realdry.py` (simulated counts on the real layout; no outcome).
- **Guarded runner** (`p2_run.py`): refuses without the tag, with any frozen path changed, with
  a config hash differing from the tag's, with the preregistration hash unlogged, with any open
  config item (`p2_analysis.config_complete`), or with a raw file not matching its provenance
  sha256.
