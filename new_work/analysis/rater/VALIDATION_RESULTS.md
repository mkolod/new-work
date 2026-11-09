# Paper 2 rater validation: results (pre-freeze, exploratory)

Computed 2026-11-09 by `validation_analysis.py` (this folder) from
`data/interim/p2/rater/validation_*.parquet` (runs ended 2026-11-08 22:30 PT; ledger
`runs.jsonl`), the frontier-chat replies in `frontier_chat/` and the pinned Eloundou et al. file
(`data/raw/eloundou_gpts/2026-10-24/full_labelset.tsv`). Tables: `results/*.csv`, all numbers:
`results/summary.json`. The Paper 2 preregistration is not yet frozen; nothing here changes a
setting or a rater role, and every result is reported whatever it shows. E3 is folded into E2
throughout (`validation_stats`). κ3 is Cohen's κ on three categories, κE1 is κ on E1 versus not,
and ρ_occ is the Spearman correlation across occupations of the mean β score (E0 = 0, E1 = 1,
E2 = 0.5).

The script reproduces every logged Qwen3.5, Astra and Fable number of 2026-11-08 exactly (κ3,
bootstrap intervals, paired differences, model-pair κ, three-model majority, wording statistics,
β means, slope, SOC tilt).

**Update 2026-11-09 (author decision on missing labels).** The modal label is now taken over the
wordings that gave a usable label (the first usable one when they have no mode); an item is
missing only if no wording gives a label (`p2_secondary.modal_label`, `p2_rater.finalize`). The
script was rerun with that rule. Qwen3.5 has no missing wording, so none of its numbers changes.
The gpt-oss modal numbers below are the new ones: it now has a modal label on all 9,689 items and
all 300. The numbers under the superseded rule (an item missing any wording gets no label;
9,405 and 291 items) are kept beside them, marked "superseded". gpt-oss first-wording and wording
statistics, and the Astra and Fable numbers, do not change.

## 1. Full validation set (9,689 held-out tasks, 461 occupations)

### Missing labels

| | wording 0 (p1) | wording 1 (p2) | wording 2 (p3_form) |
|---|---|---|---|
| Qwen3.5-122B-A10B missing | 0 | 0 | 0 |
| gpt-oss-120b missing | 0 | 0 | **284 (2.93%)** |

All 284 gpt-oss misses are multi-label answers (two or more distinct E-labels in the final answer)
on the third wording; no call was truncated. That is above the 2% parse-failure gate, which was
checked only on the 50-item timing pilot (2 of 150 calls, 1.3%). It is reported here as a fact. No
decision has been taken on it.

How missing labels are handled (author decision 2026-11-09): the modal label is taken over the
wordings with a usable label, so each of the 284 items gets the mode of its first two wordings, or
the first wording's label when those two differ. No item is left without a label. The 284 items
are not a random draw: their human labels are E0/E1/E2 48.2/12.0/39.8%, against
53.7/15.3/31.0% on the other 9,405. *Superseded rule (2026-11-07 to 2026-11-09):* an item with any
missing wording had no modal label, so the gpt-oss agreement used 9,405 items. The sensitivity
check reported earlier under the superseded rule (modal over the available wordings: κ3 0.397,
agreement 0.636, κE1 0.297, ρ_occ 0.893) is now the gpt-oss result itself.

### Headline agreement with the human labels

| | Qwen3.5 | gpt-oss | gpt-oss, superseded rule |
|---|---|---|---|
| items with modal label | 9,689 | 9,689 | 9,405 |
| modal κ3 | 0.451 | 0.397 | 0.399 |
| modal agreement (3 cat.) | 0.685 | 0.636 | 0.638 |
| κE1 | 0.306 | 0.297 | 0.300 |
| agreement E1 vs not | 0.834 | 0.768 | 0.769 |
| ρ_occ (Spearman, occupation β) | 0.901 | 0.893 | 0.893 |
| Pearson, occupation β | 0.887 | 0.880 | 0.881 |
| κ3 by wording p1 / p2 / p3 | 0.442 / 0.451 / 0.434 | 0.398 / 0.356 / 0.389 | (same) |
| label shares E0/E1/E2 (rater) | 60.2 / 12.5 / 27.3% | 56.1 / 25.4 / 18.5% | 56.0 / 25.6 / 18.4% |
| label shares E0/E1/E2 (human, same items) | 53.5 / 15.2 / 31.3% | 53.5 / 15.2 / 31.3% | 53.7 / 15.3 / 31.0% |

### Wording agreement (items with all three wordings; unchanged by the 2026-11-09 rule)

| | Qwen3.5 | gpt-oss |
|---|---|---|
| all three wordings agree | 78.4% | 64.3% |
| no mode (three different labels) | 1.3% | 2.4% |
| κ p1–p2 / p1–p3 / p2–p3 | 0.833 / 0.701 / 0.675 | 0.563 / 0.664 / 0.581 |
| agreement with humans, wordings unanimous | 0.752 | 0.727 |
| agreement with humans, wordings split | 0.442 | 0.477 |

### κ3 by task type

| | Qwen3.5 | gpt-oss | gpt-oss, superseded rule |
|---|---|---|---|
| Core | 0.442 (n 6,630) | 0.384 (n 6,630) | 0.386 (n 6,428) |
| Supplemental | 0.449 (n 2,412) | 0.417 (n 2,412) | 0.420 (n 2,350) |
| no task type in the file | 0.453 (n 647) | 0.390 (n 647) | 0.390 (n 627) |

### Occupation level and level calibration

| | Qwen3.5 | gpt-oss | gpt-oss, superseded rule |
|---|---|---|---|
| occupations / median tasks each | 461 / 20 | 461 / 20 | 461 / 20 |
| mean occupation β, human | 0.301 | 0.301 | 0.302 |
| mean occupation β, rater | 0.254 | 0.338 | 0.341 |
| OLS slope of rater β on human β | 0.856 | 1.000 | 1.002 |
| Spearman (tilt, human level) across occupations | −0.361 | +0.045 | +0.044 |
| Spearman (tilt, human level) across SOC groups | −0.385 | +0.115 | +0.127 |

Tilt is rater β minus human β, averaged over a 2-digit SOC group's occupations
(`results/fullset_tilt_*.csv`). Qwen is most negative in SOC 19 (−0.131), 33 (−0.127),
41 (−0.111), 17 (−0.096) and 13 (−0.087), and positive in SOC 15 (+0.069), 23 and 31. gpt-oss is
most negative in SOC 33 (−0.048), 41 (−0.037), 21 (−0.022) and 19 (−0.012). It is most positive
in SOC 23 (+0.218, only 3 occupations), 15 (+0.165), 11 (+0.110), 31 (+0.087) and 13 (+0.087)
(superseded rule: 41 −0.034, 19 −0.009; 23 +0.211, 11 +0.114, 31 +0.098, 13 +0.090).
So Qwen sits below the human level and compresses it (slope 0.86). gpt-oss sits above it (more
E1, fewer E2) with a slope near 1.

### Qwen3.5 against gpt-oss

On all 9,689 items: κ3 0.581, agreement 0.757 (superseded rule, 9,405 items: 0.582, 0.757). On
the first wording: κ3 0.599, agreement 0.775. Occupation β: Spearman 0.938, Pearson 0.931
(superseded: 0.939, 0.931).

## 2. The 300-item frontier subset

The draw is the same as before: 2,000-draw item bootstrap, seed 3, on all 300 items. In each draw,
a rater's κ3 uses the drawn items it labelled. A paired difference uses the drawn items both
raters labelled: all 300 (under the superseded rule gpt-oss modal had 9 missing, n 291).

| rater | n | κ3 [95% CI] | agree3 | κE1 | agreeE1 | ρ_occ | E0/E1/E2 % |
|---|---|---|---|---|---|---|---|
| human | 300 | | | | | | 55.0 / 16.7 / 28.3 |
| GPT-6 Astra | 300 | 0.433 [0.346, 0.515] | 0.680 | 0.296 | 0.820 | 0.626 | 63.0 / 13.3 / 23.7 |
| Fable 5.1 | 300 | 0.418 [0.336, 0.499] | 0.647 | 0.296 | 0.743 | 0.617 | 54.0 / 29.7 / 16.3 |
| Qwen3.5 modal | 300 | 0.421 [0.335, 0.500] | 0.670 | 0.222 | 0.817 | 0.630 | 59.7 / 10.3 / 30.0 |
| Qwen3.5 p1 | 300 | 0.448 [0.361, 0.530] | 0.687 | 0.271 | 0.827 | 0.623 | 60.7 / 10.7 / 28.7 |
| gpt-oss modal | 300 | 0.367 [0.287, 0.446] | 0.620 | 0.250 | 0.737 | 0.575 | 55.7 / 27.7 / 16.7 |
| *gpt-oss modal, superseded rule* | 291 | 0.381 [0.299, 0.460] | 0.629 | 0.260 | 0.739 | 0.611 | 55.7 / 27.8 / 16.5 |
| gpt-oss p1 | 300 | 0.412 [0.329, 0.489] | 0.653 | 0.286 | 0.767 | 0.580 | 58.3 / 24.0 / 17.7 |
| majority Astra+Fable+Qwen | 300 | 0.440 | 0.680 | 0.317 | 0.813 | 0.606 | 61.3 / 16.0 / 22.7 |
| majority Astra+Fable+gpt-oss | 300 | 0.422 | 0.663 | 0.335 | 0.790 | 0.586 | 60.0 / 22.3 / 17.7 |
| *majority Astra+Fable+gpt-oss, superseded* | 291 | 0.438 | 0.674 | 0.349 | 0.794 | 0.621 | 60.1 / 22.3 / 17.5 |
| majority of 4 models (strict; 2–2 ties none) | 272 | 0.453 | 0.695 | 0.358 | 0.816 | 0.594 | 62.1 / 18.8 / 19.1 |
| *majority of 4 models, superseded* | 273 | 0.449 | 0.692 | 0.358 | 0.817 | 0.592 | 61.9 / 18.7 / 19.4 |

The three-model majorities use `modal_label`: with no mode they take the first rater's label
(Astra). ρ_occ is computed over 213 occupations (199 for the four-model majority; under the
superseded rule 210 for gpt-oss modal and the gpt-oss majority). On these 9 items the gpt-oss
label now comes from its first two wordings and mostly disagrees with the humans, so gpt-oss
modal κ3 on the 300 falls from 0.381 to 0.367.

Paired κ3 differences (row minus column, bootstrap 95% interval):

| a − b | diff | 95% CI |
|---|---|---|
| Astra − Fable | +0.015 | [−0.059, +0.088] |
| Astra − Qwen modal | +0.012 | [−0.065, +0.084] |
| Astra − Qwen p1 | −0.015 | [−0.088, +0.055] |
| Astra − gpt-oss modal | +0.066 | [−0.014, +0.140] (superseded: +0.065 [−0.016, +0.140]) |
| Astra − gpt-oss p1 | +0.021 | [−0.049, +0.095] |
| Fable − Qwen modal | −0.002 | [−0.082, +0.077] |
| Fable − Qwen p1 | −0.030 | [−0.106, +0.048] |
| Fable − gpt-oss modal | +0.051 | [−0.021, +0.125] (superseded: +0.046 [−0.029, +0.118]) |
| Fable − gpt-oss p1 | +0.007 | [−0.070, +0.083] |
| Qwen modal − Qwen p1 | −0.027 | [−0.064, +0.003] |
| Qwen modal − gpt-oss modal | +0.054 | [−0.026, +0.130] (superseded: +0.057 [−0.027, +0.136]) |
| Qwen modal − gpt-oss p1 | +0.009 | [−0.066, +0.086] |
| Qwen p1 − gpt-oss modal | +0.081 | [+0.006, +0.155] (superseded: +0.086 [+0.009, +0.163]) |
| Qwen p1 − gpt-oss p1 | +0.036 | [−0.034, +0.108] |
| gpt-oss modal − gpt-oss p1 | −0.044 | [−0.085, −0.001] (superseded: −0.046 [−0.089, −0.002]) |

Model-to-model κ3 (agreement): Astra–Fable 0.599 (0.767), Astra–Qwen modal 0.629 (0.800),
Astra–gpt-oss modal 0.587 (0.763), Fable–Qwen modal 0.560 (0.737), Fable–gpt-oss modal 0.633
(0.783), Qwen modal–gpt-oss modal 0.548 (0.733) (superseded rule: 0.586, 0.626, 0.539). For the first wording: Astra–Qwen p1 0.652,
Astra–gpt-oss p1 0.660, Fable–Qwen p1 0.568, Fable–gpt-oss p1 0.612, Qwen p1–gpt-oss p1 0.620.
The full list is in `results/subset300_model_pairs.csv`.

## 3. GPT-4-label lineage check (exploratory; specified in commit 3288b83 before running)

The specification is in docs/decisions.md, 2026-11-08. The GPT-4 labels are the task-level
`gpt4_exposure` column of the pinned Eloundou file. The file also has `gpt4_exposure_alt_rubric`,
which the specification does not name, so it is not used. The labels were matched to the items on
(occupation, task text, human label): every item matched, and no key is duplicated. E3 is folded
into E2. The bootstrap is 2,000 item draws, seed 20261109, with the paired difference
κ(GPT-4) − κ(human) computed on the same draw. The check is descriptive only and has no verdict.

| rater | n | κ3 vs GPT-4 | agree vs GPT-4 | κ3 vs human | agree vs human | κ(GPT-4) − κ(human) [95%] |
|---|---|---|---|---|---|---|
| Qwen3.5 modal | 9,689 | 0.585 | 0.751 | 0.451 | 0.685 | +0.135 [+0.119, +0.152] |
| Qwen3.5 p1 | 9,689 | 0.588 | 0.753 | 0.442 | 0.681 | +0.146 [+0.129, +0.164] |
| gpt-oss modal | 9,689 | 0.483 | 0.670 | 0.397 | 0.636 | +0.086 [+0.070, +0.102] |
| *gpt-oss modal, superseded rule* | 9,405 | 0.485 | 0.671 | 0.399 | 0.638 | +0.085 [+0.068, +0.102] |
| gpt-oss p1 | 9,689 | 0.458 | 0.659 | 0.398 | 0.645 | +0.060 [+0.044, +0.076] |
| GPT-6 Astra | 300 | 0.491 | 0.693 | 0.433 | 0.680 | +0.058 [−0.041, +0.158] |
| Fable 5.1 | 300 | 0.438 | 0.633 | 0.418 | 0.647 | +0.020 [−0.068, +0.115] |

For reference, GPT-4 against the humans is κ3 0.439 (agreement 0.657) on the 9,689 and κ3 0.375
(0.617) on the 300. Every rater agrees more with GPT-4's labels than with the humans'. The gap is
largest for Qwen3.5 (about +0.14) and smaller for gpt-oss (+0.06 to +0.09). For the two frontier
raters, on 300 items, the intervals include zero. Under the reading fixed in advance, a clearly
positive difference suggests a shared lineage with GPT-4 or contamination. Some of the gap may
also reflect the human labels being noisier than any model's: GPT-4 itself agrees with the humans
only at κ3 0.44. The check cannot separate these readings.

## 4. Determinism rerun

Each validate run re-rated a seeded 200-item draw (`items.sample(200, random_state=20261105)`).
Only a digest comparison was kept: `runs.jsonl` records `{"n": 200, "same": false}` for both
models. The rerun labels themselves were not saved (`rate_items(..., out=None)`), and the
llama-server logs hold only timings. So the share of identical labels and the κ between passes
cannot be computed from what exists. The digest is computed over (item_id, modal label), so the record
shows only that, for each model, at least one of the 200 items had a different modal label (or,
for gpt-oss, a modal label in one pass and none in the other) between the two passes. That is expected at temperature
0.7 (Qwen) and 1.0 (gpt-oss) with concurrent batching, as the 2026-11-07/08 settings entry noted.
An item-level figure would need a new rerun of the 200 items, and the weights were deleted on
2026-11-09 at the author's request. They are sha256-pinned in `pins.json`, so the same files can
be downloaded again.

**Logging fix (2026-11-09).** `p2_rater._gpu_run` now passes the rerun through
`p2_rater.determinism_record`, which saves both passes' item-level labels (item_id, pass, label per
wording, raw answer, finish reason, modal label) to `<run output>_determinism.parquet` and writes
to `runs.jsonl`, beside the digest comparison, the number and share of items with the same modal
label, the number with the same label on every wording, and the file's path and sha256. Any later
rerun (including the H2 rating runs) is therefore measurable. The 2026-11-08 records are left as
they are. Per the author (2026-11-09), they are reported as is, and the spread across the three
wordings (section 1) is the measured label noise.
