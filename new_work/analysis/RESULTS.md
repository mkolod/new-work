# Paper 2: results of the frozen real run and its logged deviations

**Runs.** Three outputs, all from `python -m ailabor.analysis.p2_run` on the `p2-results` branch,
all against the tag `prereg-p2-v1` (commit bc83316, the author's merge of PR #143), config sha256
f02abe9b…1242 and preregistration sha256 5f3a29da…7b66 equal to the tagged ones, `dirty: false`:

| Output | Head | Written (UTC) | Frozen-path diff from the tag | What it is |
|---|---|---|---|---|
| `findings.yaml` | 7c7fa57 | 2026-11-10 05:30 | deviation 1 (8ffa6fdb…bd7) | the frozen run, the record |
| `findings_deviation2.yaml` | cfc4cae | 2026-11-10 05:38 | deviations 1–2 (9ac68586…5b7966f) | robustness 11 only (May 2024 end point) |
| `findings_deviation3.yaml` | e20e1d2 | 2026-11-10 07:11 | deviations 1–3 (9088c1ff…6acc) | the whole analysis with corrected title matching |

Deviation 1 (robustness-6 task IDs stored as text) changes no estimate. Deviation 2 fixes a pooling
bug that left robustness 11 empty. Deviation 3 fixes the title matcher, which ignored the Census
index's printed conventions; its four rules were written in docs/decisions.md before any corrected
number was computed. **Every table below gives the frozen result first and the deviation-3 result
beside it, labelled as a deviation.** Where the two agree to every digit (H2, H4's estimates, S1,
S2, S4, S5, S7) a single number is shown. Nothing here was rerun for this write-up; every number
is read from the three yaml files, `rater/runs.jsonl` and `rater/VALIDATION_RESULTS.md`, and the
arithmetic added here is marked.

Labels are the preregistered ones (section 2), shown in a column and never as verdicts: *no
difference of practical size* (the 90% interval inside ±Δ), *inconclusive* (neither that nor
adjusted p < 0.05), and *descriptive* for H3. H1 is in log rate ratio per sd of exposure (Δ = log
1.25 ≈ 0.223); θ in exposure points on the 0–1 beta scale (Δ = 0.10); H4 in log points (Δ 0.05 for
jobs, 0.03 for wages).

## The answer in one paragraph

Exposure to AI did not tilt the creation of new job titles in either direction by anything near
the margin. The exposure gradient in the share of write-ins that match no index title moved by
**+0.0035** per sd between the 2019 and 2024 samples in the frozen run (90% interval −0.0145 to
+0.0216, Holm p 0.772) and by **−0.0030** after the matching fix (−0.0304 to +0.0244, Holm p
0.848): *no difference of practical size* both times, worded descriptively because the 2009→2019
pre-trend trips the preregistered gate. New O\*NET tasks are rated **0.055 points more exposed**
than the existing tasks of the same occupations (90% interval −0.043 to +0.154): *inconclusive*,
from 59 new tasks, with an MDE (0.163) larger than the margin; new work shows no sign of being a
refuge, and the data cannot rule out that it is one. The frozen run's most striking number, a
software group producing far fewer new titles than its exposure predicts (−0.639, randomisation
p 0.001), **came largely from the matching defect**: corrected, it is −0.171 (90% −0.464 to
+0.123, p 0.318). Software jobs and pay in the OEWS grew more than the group's exposure and own
trend predict (+0.167 and +0.023 log points) with placebo intervals that span zero widely
(*inconclusive*, as the no-power statement expected).

## Headline results

| | Run | Estimate | 90% CI | 95% CI | p (raw) | Holm / BH | MDE | Label |
|---|---|---|---|---|---|---|---|---|
| **H1** new-title gradient (ACS write-ins) | frozen | +0.0035 | [−0.0145, +0.0216] | [−0.0180, +0.0250] | 0.772 | Holm 0.772 | 0.031 | no difference of practical size (descriptive wording) |
| | deviation 3 | −0.0030 | [−0.0304, +0.0244] | [−0.0357, +0.0296] | 0.848 | Holm 0.848 | 0.047 | no difference of practical size (descriptive wording) |
| **H2** θ, new minus existing tasks | both | +0.0551 | [−0.0434, +0.1535] | [−0.0633, +0.1735] | 0.350 | Holm 0.701 | 0.163 | inconclusive |
| H3 software new titles | frozen | −0.639 | [−0.779, −0.498] | [−0.805, −0.472] | 0.001 | — | not computed | descriptive |
| | deviation 3 | −0.171 | [−0.464, +0.123] | [−0.527, +0.186] | 0.318 | — | not computed | descriptive |
| H4a software jobs (OEWS) | frozen | +0.167 | [−0.041, +0.376] | [−0.079, +0.414] | 0.177 | BH 0.353 | not computed | inconclusive |
| | deviation 3 | +0.167 | [−0.041, +0.376] | [−0.076, +0.410] | 0.182 | BH 0.363 | not computed | inconclusive |
| H4b software wages (OEWS) | frozen | +0.023 | [−0.050, +0.095] | [−0.060, +0.106] | 0.556 | BH 0.556 | not computed | inconclusive |
| | deviation 3 | +0.023 | [−0.049, +0.094] | [−0.061, +0.107] | 0.551 | BH 0.551 | not computed | inconclusive |

H1's p of record is the studentised permutation p (999 draws); H3's and H4's are randomisation p
against matched placebo groups, with inverted intervals. The H1 MDE is the one stored in the
findings (2.8 × the CR1 se); the dry-run record (section 12) is 0.101–0.346 depending on layout
and dispersion. H4's deviation-3 numbers differ from the frozen ones only through the placebo
draws (the generator reaches H4 after H3's placebo sets, whose number changed from 2,062 to
2,105); the estimates are identical.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/frozen/p2_estimates-dark.png">
  <img alt="Coefficient plot, frozen run: H1 near zero inside its margin, H2 inconclusive, H3 far below zero, H4a and H4b positive with wide intervals" src="../figures/frozen/p2_estimates-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/deviation3/p2_estimates-dark.png">
  <img alt="Coefficient plot, deviation 3: H1 near zero inside its margin, H2 unchanged, H3 now −0.17 with an interval crossing zero, H4 unchanged" src="../figures/deviation3/p2_estimates-light.png" width="800">
</picture>

## Why there are two runs: the title matcher missed the index's conventions

A write-in counts as a new title when its normalised text matches no normalised title in the
reference index (section 4.1). The frozen matcher compared write-ins with index entries *as
printed*, and the Census Alphabetical Index prints many ordinary titles with its own conventions:
backslash qualifiers (`Cashier\ ns`), cross-references (`X See "Y"`), education and residual
qualifiers (`… less than bachelors degree`, `… other specified or ns`) and inverted word order
(`Engineer acoustical`). So "cashier", "nurse", "driver", "teacher" and "waitress" were all "new".
**78% of 2019 write-ins and 75% of 2024 write-ins counted as new** (8,153 of 10,411 and 7,779 of
10,332). Deviation 3 adds the stripped and reordered forms to the index (it only adds; nothing
that matched before stops matching) and brings that to **51% and 50%** (5,312 and 5,130). The
rest are mostly vague or misspelled entries ("MANAGER", "CUST SVC REP"), which no index rule can
place, so the outcome of H1 and H3 is a **non-match rate**, not a count of genuinely new work, in
both runs.

The defect reaches H1 (its outcome), H3, ν, robustness 1–4, 13 and 14, the H1 and H3 magnitudes
and H2's new-title wage bill. It does not reach θ, S1, S2, S4, S5, S7 or H4. **S3 is a special
case:** its title items were built and rated with the frozen classification, so deviation 3
carries S3 unchanged; a corrected S3 would need the titles re-rated.

**ν for the flagship (section 10.9), reported as a non-match rate:** write-ins matching no index
title, per 1,000 write-ins per year since the reference edition.

| | 2019 sample | 2024 sample |
|---|---|---|
| frozen | 279.7 [95% 267.0, 292.4] | 167.3 [159.0, 175.6] |
| deviation 3 | 182.2 [170.8, 193.7] | 110.3 [103.1, 117.6] |

About half of the deviation-3 rate is still vague or misspelled entries, so neither row is a rate
of new work; the flagship should read it as an upper bound. The preregistered breakdown by exposure
tercile is not in the findings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/deviation3/p2_new_title_rate-dark.png">
  <img alt="Deviation 3: share of write-ins matching no index title by exposure bin for 2009, 2019 and 2024, with PPML fits; the 2019 and 2024 slopes are close" src="../figures/deviation3/p2_new_title_rate-light.png" width="800">
</picture>

Frozen version: [`../figures/frozen/p2_new_title_rate-light.png`](../figures/frozen/p2_new_title_rate-light.png).

## H1: no tilt in new-title creation, in either run

```math
\log \mathbb{E}[k_{o,t}] = \alpha_o + \gamma_t + \beta_1\,E_o\,\mathbb{1}[t = 2024] + \log n_{o,t}
```

Binomial-form PPML on 511 occupation units (452 in the fit, 59 with no non-match in either sample
dropped; deviation 3: 451 and 60), 10,411 and 10,332 write-ins. Beside the permutation p: CR1 se
0.0110, p 0.749 (deviation 3: 0.0167, p 0.856); the unstudentised permutation p, not of record,
is 0.751 (0.829). In percent, +0.35% and −0.30% per sd. Both 90% intervals lie inside ±0.223 by a
wide margin: at most a 2–3% tilt per sd either way.

**Pre-trend and gate (section 8).** The same PPML on 2009→2019, scaled to five years, gives
β₁ᵖʳᵉ = +0.0177 (se 0.0079, p 0.025; deviation 3: +0.0279, se 0.0080, p 0.0005). Raw p < 0.05 and
the widened M̄ = 1 interval includes zero, so **H1 is worded as descriptive, not causal, in both
runs**; the numbers are the same in both wordings. Rambachan–Roth intervals: frozen M̄ = 0.5
[−0.027, +0.034], **M̄ = 1 [−0.036, +0.043]**, M̄ = 2 [−0.053, +0.060]; deviation 3 M̄ = 0.5
[−0.050, +0.044], **M̄ = 1 [−0.064, +0.058]**, M̄ = 2 [−0.091, +0.085]. All lie inside ±Δ. The
2009 question wording differs from 2019's and 2024's (identical to each other), so the questionnaire
change bears on the pre-trend only; the 2019 file may be autocoded and the 2024 file documents no
sampling design (disclosed with every H1 and H3 result).

**By exposure tercile** (relative to T1): T2 +0.026 [90% −0.019, +0.072], T3 +0.015 [−0.035,
+0.066] frozen; deviation 3 T2 −0.028 [−0.099, +0.044], T3 −0.003 [−0.070, +0.065].

## H2: new tasks are not shown to be less exposed, nor more

θ = **+0.0551** exposure points (CR3 se 0.0581; CR1 0.0519, jackknife 0.0562), 90% [−0.0434,
+0.1535], 95% [−0.0633, +0.1735], p 0.350, Holm p 0.701, from **N = 177 statements (59 new
incumbent-sourced tasks in the post-2022 window and their 118 comparators) in G = 33
occupations**. *Inconclusive*: the interval contains zero and reaches past +Δ. The MDE in the
findings is **0.163, above Δ = 0.10**, so the design could not have placed θ inside ±0.10 unless
the truth were near zero and the noise kind. On section 11's scale, θ moves new work from the
median occupation's exposure to about the 60th percentile (60.4). θ is identical in both runs (it
does not use title matching). Power at Δ from the dry run is not in the findings.

**The AI-mention split.** No new task and no comparator was flagged by the frozen AI-mention list
(0 of 59, 0 of 118), so the secondary θ on all statements equals the primary to every digit, and
**the mean exposure of flagged new statements is not defined (no statements)**; the findings store
it as NaN with n = 0, which is an empty set, not a missing computation.

**Level-calibrated θ (preregistered sensitivity, outside Holm):** +0.0498 [90% −0.0291, +0.1288;
95% −0.0451, +0.1448], p 0.293; section 11 restatement 59.4th percentile. The map is fitted on
461 validation occupations by SOC major group (six small groups pooled).

**Rater lineage, stated with every H2 result.** On the 9,689 held-out validation tasks the primary
rater (Qwen3.5-122B-A10B) agrees more with Eloundou et al.'s GPT-4 labels than with their human
labels: κ3 0.585 against 0.451, **difference +0.135 [95% +0.119, +0.152]** (gpt-oss-120b +0.086
[+0.070, +0.102]). The check cannot separate a shared model judgement from training exposure or
from noise in the human labels. It bears on θ because the comparators are existing statements,
many in the published set, while the new tasks are not.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/frozen/p2_task_exposure_gap-dark.png">
  <img alt="Rated exposure of new versus existing tasks by occupation: the gaps scatter on both sides of zero, mean +0.055" src="../figures/frozen/p2_task_exposure_gap-light.png" width="800">
</picture>

## H3: the software group's title deficit mostly disappears once matching is fixed

The frozen run puts the software group (SOC 15-1251/1252/1253) at **−0.639** log points below the
new-title rate its exposure predicts (randomisation p 0.001 against 2,062 matched placebo sets;
90% [−0.779, −0.498]). After deviation 3 it is **−0.171** (p 0.318, 2,105 sets; 90% [−0.464,
+0.123]). **Most of the frozen association was the matching defect:** only the matcher changed between
the two runs, and the estimate moved from −0.639 to −0.171 and from far outside the placebo
spread to inside it. H3 is descriptive (D-2.5); the corrected estimate's interval spans a fall of about 37% to
a rise of about 13%, as the no-power statement of section 2 foresaw. Without the exposure term
(robustness 9): −0.633 (p 0.003) frozen, −0.172 (p 0.311) deviation 3. The same questionnaire and
sampling disclosures as H1 apply.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/deviation3/p2_software_placebo-dark.png">
  <img alt="Deviation 3: H3, H4a and H4b software estimates against their placebo distributions; each lies inside the placebo spread" src="../figures/deviation3/p2_software_placebo-light.png" width="800">
</picture>

Frozen version: [`../figures/frozen/p2_software_placebo-light.png`](../figures/frozen/p2_software_placebo-light.png).

## H4: software jobs and pay grew more than predicted, with wide placebo intervals

Long difference May 2019 → May 2025 beyond the group's exposure and its own 2013→2019 trend, on
the strict software unit (776 units for jobs, 772 for wages), with 2,000 size-matched placebo
triples from about 370 donors. H4a +0.167 (HC1 se 0.025, which ignores the single treated group;
the placebo interval is the one of record), H4b +0.023 (HC1 0.005); both *inconclusive*. The
software R&D amortisation rule (IRC section 174, tax years after 2021) falls on the same
occupations and dates and is not separable from AI here.

| Row (H4a jobs / H4b wages) | H4a | 90% CI | p | H4b | 90% CI | p |
|---|---|---|---|---|---|---|
| Main (frozen) | +0.167 | [−0.041, +0.376] | 0.177 | +0.023 | [−0.050, +0.095] | 0.556 |
| 9 without exposure term | +0.181 | [−0.017, +0.379] | 0.131 | +0.010 | [−0.061, +0.081] | 0.770 |
| 10 tech-industry share control | +0.161 | [−0.052, +0.374] | 0.192 | +0.039 | [−0.032, +0.110] | 0.354 |
| 11 May 2024 end point (**deviation 2**) | +0.184 | [−0.002, +0.371] | 0.107 | +0.021 | [−0.043, +0.085] | 0.611 |
| 15 narrow software-only unit | +0.102 | [−0.053, +0.256] | 0.257 | +0.042 | [−0.026, +0.111] | 0.293 |
| Placebo date 2013→2019 (lag 2007→2013) | +0.100 | [−0.059, +0.259] | 0.286 | +0.011 | [−0.054, +0.075] | 0.759 |

Deviation-3 placebo p for these rows differ in the third decimal (draws only): 0.130/0.773,
0.190/0.344, 0.256/0.283, 0.294/0.768. **Robustness 11:** in `findings.yaml` it is NaN throughout
and its recorded **p = 0.0 is spurious** (every comparison with NaN is false); the frozen
aggregation pooled only 2007/13/19/25. The fixed code in `findings_deviation2.yaml` gives the row
above (95% H4a [−0.046, +0.415], H4b [−0.053, +0.095]; 2,000 triples from a fresh seeded
generator). The deviation-3 run, which carries the same fix with different draws, gives the same
estimates with p 0.116 [90% −0.005, +0.374] and 0.627 [−0.044, +0.086]. May 2024 pools 2021–24
and is partly pre-period (labelled *overlapping*).

**Data scientists and research scientists (S6).** No donor triple qualified for either (the
matching window, about 15–62 thousand, cannot hold three donors of at least 50 thousand), so there
is **a point estimate and an HC1 se only, and no inference**; no alternative test was run (author
decision 2026-11-09). Data scientists: H4a +0.173 (se 0.160), H4b −0.217 (0.036); research
scientists: H4a +0.043 (0.026), H4b −0.046 (0.006). Their tech-share and placebo-date rows are in
the findings on the same terms (data scientists' placebo-date H4a is +2.95). Their H3 terms (CR1, one-occupation dummies): data scientists
+0.012 [90% −0.013, +0.036] frozen, −0.030 [−0.073, +0.014] deviation 3; research scientists
−1.072 [−1.090, −1.055] and −1.062 [−1.094, −1.030].

## Magnitudes (section 11), with what they measure

| | Frozen | Deviation 3 | Base and counterfactual |
|---|---|---|---|
| H4a jobs | 732,900 [95% −306,000, +2,062,000] | 732,900 [−293,400, +2,042,000] | May 2019 employment of the **strict H4 unit, 4.02 million**, × (e<sup>β</sup> − 1) |
| H4 wage bill, $ a year | 81.0 billion [corners −53.1, +246.3] | 81.0 billion [−52.2, +244.6] | strict unit, May 2019 mean wage $98,090 |
| H4 worker units at May 2021 wages | 696,600 | 696,600 | |
| H3 new-title jobs, prereg formula | −374,000 [−438,000, −298,000] | −103,000 [−269,000, +134,000] | software emp. May 2025 1.967M × 2024 non-match share (0.403 / 0.333) × (e<sup>β</sup> − 1) |
| H3, J₁ convention (arithmetic here) | −708,000 [−980,000, −478,000] | −122,000 [−455,000, +111,000] | same base × (1 − e<sup>−β</sup>) |
| H1 J₁ jobs, tercile 1 / 2 / 3 | −139,600 / −8,800 / +158,400 | +84,400 / +7,200 / −97,500 | Σ emp × s₂₀₂₄ × (1 − e<sup>−β₁E</sup>) |
| H1 J₁ wage bill, tercile 1 / 3, $ | −6.7 / +13.3 billion | +4.0 / −8.4 billion | 95% intervals tens of billions either side of zero |
| H2 new-title wage bill above / below median E | $5.43 / $2.60 trillion | $3.61 / $1.76 trillion | wage bill of all non-matching write-ins |

**Reading them.** H4's 733,000 jobs and $81.0 billion are on the strict unit, which includes the
residual "all other" manager and business-specialist codes, not on "software jobs"; the ACS
software group (S7) had 2.06 million workers in 2019. (The prereg's translation of Δ₄ₐ, about
85,000 jobs at May 2021 levels, implies a base of under 2 million, not the strict unit's 4.02
million.) H3's prereg formula applies e<sup>β</sup> − 1 to the *observed* share, i.e. it treats the 2024
share as the no-change baseline; H1's J₁ removes the tilt from the observed share, which for H3
is s(1 − e<sup>−β</sup>); both are shown. **H1, H3 and H2's wage bill all scale with the new-title share, so
they inherit the matching defect, and even the corrected values count every vague or misspelled
write-in as new work: they are upper bounds driven by non-matches**, not sizes of new
employment. The H2 trillions make the point: no reading of new work is that large.

## Secondary analyses (one line each; both runs where they differ)

| Analysis | Frozen | Deviation 3 | Reading |
|---|---|---|---|
| S1 new-task share per update × E × post (258 occ., 1,234 updates) | −0.0012 [95% −0.0063, +0.0039], p 0.652, BH q 0.789 | same | no corroborating tilt; cross-sections pre −0.0046 (se 0.0018), post −0.0087 (0.0019) |
| S2 AI-keyword titles, share of write-ins | T1–T2 0 both years; T3 0.03% → 0.05%; software 0 → 1.4% (n 144) | same | descriptive; a handful of titles |
| S3 rated exposure, new minus existing titles (10,835 items, 304 occ.) | +0.0036 [90% −0.0187, +0.0259], p 0.789, q 0.789; calibrated −0.0007, p 0.943 | carried unchanged (items not rebuilt) | frozen classification; lineage +0.135 applies |
| S4 why a human, new vs existing (177) | presence 76% vs 75%, institutions 19% vs 17%, preferences 5% vs 7%, cost 0% vs 2% | same | differences within ±0.02 (se 0.01–0.05) |
| Non-incumbent ("Occupational Expert") new statements, mean exposure | 0.288 [95% 0.126, 0.450], n 33; calibrated 0.358 | same | reported apart from H2 |
| S5 NAICS 5415 log employment, 2023Q1–2026Q1 vs extrapolation | random walk (pretest's pick) −0.079 [90% −0.101, −0.057], q 5.7e−9, *detected*; trend-stationary −0.004 [−0.126, +0.118] | same | the branches disagree ("matters" rule); NAICS 54 excl. 5415: +0.042 (ts, picked) / +0.008 (rw) |
| S5 NAICS 5415 log real weekly wage | trend-stationary (picked) −0.049 [−0.135, +0.037], q 0.631; random walk +0.023 [−0.059, +0.106] | same | inconclusive; signs differ by branch |
| S5 software publishers, 518 | series only (no NAICS bridge, Q12) | same | |
| S6 data / research scientists | see H4; no qualifying triple, no inference | same | |
| S7 who works there (ACS) | software 2.06M (2019) → 2.68M (2024); ages 22–29 21.3% → 20.6%; women 19.8% → 20.1%; white non-Hispanic 55.8% → 50.1% | same | composition, not effects by group |
| Heterogeneity: wage T1 / T2 / T3 | +0.024 / −0.036 / −0.014 (q 0.24–0.51) | +0.027 / −0.031 / −0.054 (q 0.46) | inconclusive throughout |
| Heterogeneity: majority-degree / not | −0.023 / +0.008 (q 0.51) | +0.033 / +0.006 (q 0.46 / 0.78) | the majority-degree estimate changes sign with the fix |

## Robustness of H1 and H2, and placebo treatments

p is CR1 for rows 1–3, 13 and 14, the studentised permutation p for row 12 and the placebo
treatments, and CR3 for the H2 rows; intervals are 90% unless marked.

| Row | Frozen | Deviation 3 |
|---|---|---|
| 1 fuzzy matching | −0.008 [90% −0.068, +0.051], p 0.814 | −0.025 [−0.103, +0.054], p 0.607 |
| 2 one index (2016) for both samples | −0.008 [−0.020, +0.004], p 0.287 | −0.005 [−0.029, +0.020], p 0.757 |
| 3 within-code matching | +0.003 [−0.014, +0.021], p 0.751 | −0.009 [−0.034, +0.017], p 0.587 |
| 4 drop COVID-keyword titles | identical to main | identical to main |
| 5 unweighted | not applicable: write-in samples carry no weights | same |
| 12 Eloundou GPT-4 β | −0.009, perm. p 0.577 | +0.000, p 0.974 |
| 12 pre-2022 tasks, human β | +0.002, p 0.832 | −0.003, p 0.850 |
| 12 AIOE | −0.003, p 0.832 | −0.010, p 0.455 |
| 12 SML | +0.010, p 0.333 | +0.024 [+0.000, +0.048], p 0.108 |
| 12 Webb AI | +0.017, p 0.211 | +0.009, p 0.544 |
| 12, BH q over the five | 0.832 each | 0.54–0.97 |
| 13 Autor–Chin–Salomons–Seegmiller definition | +0.227 [−0.010, +0.464], p 0.115 | +0.423 [+0.000, +0.845], p 0.100 |
| 14 2022-index additions on exposure (491 occ.) | +0.507 [95% +0.313, +0.700], p 3.0e−7 | +0.529 [+0.343, +0.714], p 2.3e−8 |
| Placebo: Webb robots / Webb software / RTI / AIOE | +0.003 / +0.014 / −0.007 / −0.003 (perm. p 0.16–0.82) | +0.012 / +0.014 / +0.006 / −0.010 (p 0.50–0.73) |
| 6 H2, Emerging Tasks "New" (96, G 28) | −0.008 [−0.108, +0.093], p 0.896 | same |
| 7 H2, Core tasks only (54, G 16) | +0.094 [+0.003, +0.185], p 0.090; calibrated +0.081 [+0.002, +0.160], p 0.091 | same |
| 8 H2, second rater gpt-oss-120b | +0.021 [−0.090, +0.132], p 0.749; calibrated +0.026, p 0.563 | same |
| 8 H2, Eloundou human labels for comparators | +0.047 [−0.033, +0.126], p 0.327; calibrated +0.089 [+0.009, +0.169], p 0.070 | same |

Row 14 is the only strong association in the H1 family: occupations with higher exposure had more
titles added to the 2022 index, but that index may contain 2024-sample responses (flagged in
4.1e), so it is not a post-2022 measure. Row 13 rises after the fix and its 90% interval touches
zero. **Lineage, for rows 6–8 and the calibrated rows: Qwen κ vs GPT-4 minus κ vs human +0.135**;
for the gpt-oss row, +0.086. Robustness 8's check rater covers **H2's exposure ratings only**, as
the frozen code reads it; §4.4 says the check "rates every item the primary rates", and that gap
is logged (decision 2026-11-09) and stated, not a change of design.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/deviation3/p2_exposure_measures-dark.png">
  <img alt="Deviation 3: H1 and H2 under every exposure measure and the placebo treatments, all near zero" src="../figures/deviation3/p2_exposure_measures-light.png" width="800">
</picture>

Frozen version: [`../figures/frozen/p2_exposure_measures-light.png`](../figures/frozen/p2_exposure_measures-light.png).

## The rating run

Post-freeze, 2026-11-09, Spark GPU on the author's confirmation, one model at a time with pinned
weights (Qwen3.5-122B-A10B 51eab4d, gpt-oss-120b 7200b74), prompts sha256 c2181f7b…, pins
aa58c896…. Qwen rated H2 exposure and why-human (177 each), non-incumbent (33), robustness 6 (96)
and S3 (10,835; 13,885 s); gpt-oss rated H2 exposure only (177; 1,502 s, 20:57–21:23 PT). Every
item has a label; no call was truncated. Qwen left 0 wordings unparsed; **gpt-oss left 5 unparsed
(all on the third wording, all multi-label answers)**, and the modal rule still labels every item.
Seeded reruns, share of items with the same modal label:

| Qwen H2 exposure | Qwen H2 why-human | Qwen non-incumbent | Qwen robustness 6 | Qwen S3 (200-item rerun) | gpt-oss H2 exposure |
|---|---|---|---|---|---|
| 0.977 (173/177) | 0.989 (175/177) | 1.000 (33/33) | 0.990 (95/96) | 0.930 (186/200) | 0.893 (158/177) |

The estimates use the first pass; reruns enter none. Validation before the freeze: Qwen modal κ3
against the human labels 0.451, gpt-oss 0.397 (9,689 held-out tasks, 461 occupations).

## Still pending, and what the record lacks

- **Author's blind subsample (deviation 4).** Section 4.4 asked for 75 new and 75 existing items;
  H2 has 59 new. The 150 items are all 59 H2 new tasks, 16 of the 32 robustness-6 new tasks and 75
  of the 118 comparators, shuffled, shown with occupation and task text only. The rating page is
  published; κ against the primary rater (on all 150 and on the 134 H2 items) is to come.
- **Not computed, to be added:** MDE and power for H3 and H4 on the real data (the stand-in dry
  run of section 12 gave H3 3.8–7.7Δ, H4a 5.4–10.9Δ, H4b 4.7–9.2Δ); power at Δ for H2; the H1
  interval's coverage on the real layout is in section 12 (CR1 95% interval 93–97% in 31 of 36
  cells), not in the findings; ν by exposure tercile; jobs and wage bill by group for S7 (only
  shares are stored); everything exploratory under section 10.10 (augmentation/automation split,
  embedding novelty, per-occupation H4 for 15-1251/1252/1253, Indeed context).
- **S3** stays on the frozen run, flagged (author decision 2026-11-10); no corrected S3 will be built.

## Figures (post-freeze presentation, section 14)

Drawn from the findings only (`analysis/figures/real_figures.py` writes tidy CSVs to
`figures/data_frozen/` and `figures/data_deviation3/`, `make_figures.R` draws them). Figures whose
inputs do not depend on title matching (task gap, software industries, who works there) have
identical data in both folders.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/frozen/p2_software_industries-dark.png">
  <img alt="S5: quarterly log employment and real wages in NAICS 5415 with the trend-stationary and random-walk extrapolations from before 2020" src="../figures/frozen/p2_software_industries-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/frozen/p2_who_works_there-dark.png">
  <img alt="S7: shares of software and top-tercile workers by age, education, sex, race and division in 2019 and 2024" src="../figures/frozen/p2_who_works_there-light.png" width="800">
</picture>

## Update 2026-11-10: the author's blind subsample

The author rated all 150 items (deviation 4). Agreement with the primary rater is low: κ3 = 0.129 on all 150
(95% bootstrap [−0.001, 0.261]), 0.118 on the 134 H2 items, 0.178 on the new and 0.044 on the existing tasks.
Most of the disagreement sits in one cell: 32 tasks the author rated E3 (exposed only with image ability) and
the rater rated E0. The author never used E1. This is a weaker human check than the Eloundou comparison
(κ3 ≈ 0.45) and does not narrow the lineage caveat on H2; details in `rater/author_agreement.json`.

**S3 (author decision 2026-11-10).** S3 stays as the frozen run computed it and is not rebuilt: its "new
title" set was built with the defective matcher, so S3 is reported with that flag and is not read as a
comparison of new and existing work.
