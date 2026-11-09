# Pre-registration: Paper 2, New Work and Its Exposure

**Status: Approved text, ready to freeze.** Drafted 2026-10-28 by Claude; the author decided all
items Q1–Q15 on 2026-10-28 (appendix A): Q1 against the proposal (H3 and H4 secondary, so the
confirmatory family is H1 and H2), Q8 with an addition (GPU scheduling), the rest as proposed.
Text that depends on an item is marked [Q#]. The freeze follows the layout check, the rater
validation and the dry run (section 0.1).
Decisions D-2.1 to D-2.4 of the follow-up literature search
(docs/research_notes/prior_art_followup_search.md §10) are applied: the AI-mention flag, with θ excluding
flagged statements primary and θ on all new statements secondary (4.2; approved primary kept; author decision 2026-10-28, follow-up decisions on PR #77), the named Domain Source sample and release 31.0 (4.2), the novelty wording
(0.2, 16) and Crane and Soto for H4a (16); listed in appendix A (author decision 2026-10-28,
follow-up search). No item is pending.
**Dry-run decisions (author, 2026-11-01, PR #121; appendix A, table D-2.5 to D-2.9):** H3's placebo
sets restricted to sets of comparable count (6.3); H4's estimand stated with its aggregation term
and its placebo triples restricted to comparable size (6.4); S5 reports both branches with no
pretest headline (8); H1's permutation p-value is its p-value of record, with the CR1 interval's
dry-run coverage beside it (7); H1 stays the whole-economy gradient and the software effect that
enters it is disclosed (6.1). The fallbacks for H3 and H4 (descriptive if power stays unusable) and
their outcome on the re-check are in appendix A. The author confirmed the re-check items on
2026-11-02; no dry-run decision is open.
**Pre-freeze steps (2026-11-05, PR "DRAFT, do not merge: Paper 2 pre-freeze steps"):** every
section 3 source except OEWS pulled; layout check done (0.2); real-data loaders, the guarded runner
and its tests written; the open items for the author are listed in docs/decisions.md 2026-11-05
and in `pending` of config/p2_prereg.yaml (the runner refuses while any is open). Author
decisions of 2026-11-05 applied (data scientists = PUMS 1240; drop_names empty; ACSS threshold
50; 4.2 text fix; sample-design differences disclosed; implementation choices 1–8); real-layout
dry run of check 1 done (section 12); H1's permutation size on the real layout is open for the
author.
**Pre-tag work (2026-11-07, PR #143):** the author approved this document on 2026-11-06; robustness
10 is defined (author decision 2026-11-07, 6.5 and section 9); S5 and S7 are assembled and their
inputs passed a real-layout dry run of keys and shapes (0.2); the figure code of section 14 runs on
simulated data; the rater's prompts are written and its models pinned (4.4), and its validation
waits for the GPU.
**Rater decisions (author, 2026-11-09; appendix A, D-2.10 to D-2.13):** after the validation runs
(section 0.2), Qwen3.5-122B-A10B is the primary rater and gpt-oss-120b the check, with GPT-6 Astra
and Fable 5.1 exploratory; the modal label is taken over the wordings that gave a usable label; raw
labels are primary, with a preregistered level calibration by SOC major group as a sensitivity;
the determinism rerun is reported as is and future reruns save their labels (4.4). The author
confirmed the calibration's ten specification choices on 2026-11-09 (docs/decisions.md); its code
and simulated-data test are written, and no item is pending.
Numbers that the layout check or the dry run must supply are marked [layout] or [dry run]. Nothing
in this document was chosen after looking at outcomes; section 0.2 lists everything that has been
seen.

Sources of design rules: docs/HANDOFF.md (binding), docs/program_plan.md (Paper 2),
docs/econometrics_standards.md (ES; rules 3a and 8), docs/revisit_policy.md (RP),
preregistration/README.md, docs/figure_style.md, and preregistration/p3_worker_race.md,
p11_room_to_cut.md and p12_timing.md as models. Background: docs/research_notes/data_identification.md
(DI), release_calendar.md (RC), empirical.md, theory.md, transitions_reallocation.md,
landscape_gaps.md.

**Summary of what the design can and cannot show.** The paper measures new work (new job titles in
the Census public-use samples of ACS write-ins, and new O\*NET task statements) and asks three
things: whether occupations more exposed to generative AI produce more or less new work after
November 2022 than before (H1); whether the new work is itself less exposed to AI than the work it
joins (H2); and, as secondary analyses, how the software group, the most exposed large
professional group, fared in new titles (H3) and in jobs and wages (H4). **H1 and H2 are the
confirmatory family** (Holm over two). H1 and H2 are powered for their margins only if the samples
are as large as the rough numbers in section 12 suggest. **H3 and H4 are secondary (author
decision 2026-10-28, Q1) and have essentially no power at their margins:** they compare one group
of three occupations with placebo groups and, on the rough numbers, can detect only changes
several times their margins. They are reported in full, with this statement first, outside the
Holm family; **an inconclusive result is their expected outcome even under a true effect of the
size of their margins, and will be read as such, never as "no effect".** None of the estimates
identifies the effect of AI alone: the 2022–23 rate shock, the tax treatment of software R&D and
the post-COVID correction in tech hiring hit the same occupations (section 6.5).

## 0. Procedure, freezing and what has been seen

### 0.1 Freeze procedure

Follows preregistration/README.md and the Paper 12 procedure (p12_timing.md §0.1), including the
Paper 11 lesson that real-data loaders are written before the tag.

1. **Approve.** The author approves this document (PR review); every Q-item is resolved in the
   text.
2. **Layout check, before any outcome is computed [Q3].** The ingest code pulls each source of
   section 3 once (sha256 in data/provenance.jsonl, entry in config/sources.yaml). A layout test
   reads and prints only: file names, sheet and column names, codes and code vintages, row counts,
   **the number of write-ins per Census occupation code** (needed for the power calculation, not an
   outcome), O\*NET update dates and domain sources per occupation (metadata), missingness counts,
   and a table of statement counts by Domain Source value and release, for Task Statements and
   Emerging Tasks, releases 24.0 (August 2019) to 31.0 (August 2026), every value listed (4.2;
   author decision 2026-10-28, follow-up search).
   It does **not** print, match, count or classify any title or task text, does not compute any
   novelty indicator, and does not compute any OEWS, QCEW or ACS PUMS employment or wage change.
   What was read is logged in docs/decisions.md and added to section 0.2 before the freeze (Q3,
   decided 2026-10-28).
3. **Dry run on simulated outcomes** (section 13): all analysis code runs end to end on outcomes
   simulated on the real layout (real occupation list, real write-in counts, real exposure), with
   known effects, and on permuted exposure. Pass criteria are fixed in section 13.
4. **Precision** (section 12) is computed in the dry run and written here; the provisional numbers
   in section 12 are replaced, never the margins Δ.
5. **Rater validation before the freeze** (section 4.4): the exposure rater for new work is pinned
   (model, weights hash, prompts, seeds) and validated against Eloundou et al.'s published human
   labels on existing tasks of occupations **not used in H2**, so the comparator half of H2 stays
   unseen.
6. **Freeze.** The approved document, the analysis code including loaders, the title normaliser,
   the keyword lists (including the AI-mention flag list of 4.2), the rater prompts and `config/p2_prereg.yaml` are merged to main and tagged
   `prereg-p2-v1`; tag, commit and the document's sha256 are logged in docs/decisions.md.
7. **Guarded runner.** `ailabor.analysis.p2_run` refuses to start unless the tag exists, its hash
   is logged, and the frozen files are unchanged since the tag, as for Papers 1, 3, 11 and 12. Any
   later change is a deviation: logged with date and reason, reported beside the frozen result,
   never instead of it. Analyses not listed here are exploratory.

An external registry (OSF, AEA) is the author's call, as for Paper 3.

### 0.2 Already seen (before this document)

These are known to the author of the design or of this document. They cannot be unseen; no design
choice below was tuned to them.

**Exposure (treatment, not outcome).** Everything Paper 3 examined: Eloundou et al. scores at
commit 0471612; AIOE, SML, Webb and RTI on OCC2010; their correlations (AIOE–Eloundou 0.88; SML
about 0.4 with both; Webb AI 0.08 with Eloundou). Computed for this draft from the Eloundou files
(2026-10-28): 19,265 rated tasks in 923 O\*NET-SOC occupations; task-level human beta mean 0.31,
sd 0.37, within-occupation sd 0.30; share of tasks rated E1 or E2 by humans 0.47; occupation-level
human beta mean 0.30, sd 0.21, deciles 0.03 (10th), 0.11, 0.31, 0.47, 0.58 (90th). Software and
related occupations (human beta; percentile among the 923): 15-1251 programmers 0.68 (97th),
15-1253 QA analysts and testers 0.61 (93rd), 15-1252 developers 0.45 (72nd), 15-1221 research
scientists 0.50 (80th), 15-2051 data scientists 0.59 (92nd).

**Pre-period employment levels.** OEWS May 2021 national employment (Paper 3 used it as weights);
read for this draft: software group 1,706,910 jobs (15-1251 152,610; 15-1252 1,364,180; 15-1253
190,120), employment-weighted mean annual wage about $116,200, wage bill about $198 billion;
15-1221 30,840 at $142,650; 15-2051 105,980 at $108,660; all occupations 140.9 million at $58,260.
May 2021 pools survey panels from November 2018 to May 2021, all before ChatGPT.

**Task text.** O\*NET 22.0, 26.1 and 27.2 task statements were read for Paper 3 (SML weights, the
Eloundou vintage check). One fact from that check bears on new work: 98.9% of the 19,265 tasks
Eloundou et al. rated (O\*NET 27.2, February 2023) have word-for-word the same text in 26.1
(November 2021). No task text after 27.2 has been read.

**Paper 3 results.** The frozen Paper 3 run (2026-10-25): H1–H3 inconclusive, β about −1.5,
−1.1 and +1.5 pp per sd of exposure (RP §2). They concern displaced workers, not new work.

**Published figures in the program notes** (program_plan.md, empirical.md, landscape_gaps.md):
chatbots created new tasks for 8.4% of Danish workers (May 2025 version only) and 12–18% of users
report new AI workloads (Humlum–Vestergaard, retitled "Still Waters, Rapid Currents" in 2026); most current US employment is in titles introduced after 1940 (Autor et
al.); employment of 22–25-year-olds in automation-exposed jobs about 16–19% below counterfactual
(19% in the August 2026 version) and nearly 20% for young software developers (Canaries, August
2025 version, as quoted in the plan from secondary coverage); US developers a
record 2.5 million with productivity +6.0% and output +9.3% a year in 2022–25 (BU TPRI, as quoted);
"AI-titled jobs tripled since 2022" (empirical.md, via HR Dive; the primary is Adrjan, Indeed Hiring
Lab, 8 July 2026: 264 "AI-touched" US titles, 2.6% of titles, in 2022 and 822, 8.3%, in Q1 2026,
63% outside tech; author decision 2026-10-28, follow-up search). General knowledge from training of published
BLS software-developer totals (of the order of 1.5–2 million) is not used for any choice.

**Numbers seen while verifying citations (2026-10-28; section 16).** Harris (2026): new duties in
the most AI-using third of occupations from about 1 in 100 posting lines (2022) to nearly 5
(2026), four-fifths about AI, half without a related O\*NET task. Humlum–Vestergaard (2026
version): 12% of users report new workloads (about 8 pp entirely new tasks), and roughly 18% of
users perform new tasks in workplaces with chatbot initiatives (wording corrected; (author decision 2026-10-28, prior-art audit)),
53–91% of new tasks tied to AI use, AI integration about 26%; the 8.4% figure is from the May 2025 version only.
Canaries (August 2026 version): 19% (earlier 13%, 16%); 23–48 young developers a month in its CPS
appendix. Cui et al.: +26% completed tasks; Peng et al.: 55.8% faster. Yale Budget Lab: exposure
unrelated to employment changes in the CPS; Dominski–Lee: higher exposure with lower employment.
None of these is a Paper 2 outcome; no margin was set from them.

**Seen in the follow-up search (2026-10-28; section 16)** (author decision 2026-10-28, follow-up
search). *Novelty:* no paper we found scores new O\*NET task statements or new titles for AI
exposure within occupation. Chen et al. (2026) find emerging task bundles in Chinese postings less
LLM-exposed than incumbent bundles (exploratory, between-set); Autor, Chin, Salomons and Seegmiller (2026) and Harris (2026)
classify new titles or duties as technology- or AI-related. *Numbers:* Chen et al.: the 100
fastest-emerging bundles −0.11 (0–1 LLM-exposure scale) against the 500 highest-volume incumbent
bundles; mention-weighted exposure −0.012 from 2023Q4 to April 2026, while a fixed-occupation-weight
counterfactual drifts +0.012. Teutloff et al.: substitutable freelance skills −20 to −50% against
trend, machine-learning programming +24%. Espinal Maya and Jiménez Londoño: κ 0.77 between two LLM
raters and 0.85 between a blind human rating of 300 tasks and the model consensus. Crane and Soto:
coder employment "decelerated sharply" after ChatGPT but kept growing (no magnitudes in the
abstract). *O\*NET metadata* (data dictionaries for 29.0, 29.3, 30.0–30.3 and 31.0, field names and
their printed example rows only): Domain Source "AI/SME" in the 29.3 (May 2025) Emerging Tasks
example; "Analyst" in the 30.1 (December 2025) and 30.2 Task Statements examples (Cardiologists,
tasks 22689–22695, dated 12/2025, no incumbent counts); "Occupational Expert" in the 30.0 example;
31.0 (August 2026) has 18,838 Task Statements rows and 338 Emerging Tasks rows (30.3: 18,796 and
328). None of this is a Paper 2 outcome; no rule below was tuned to it.

**Metadata read while drafting (2026-10-28).** The Census indexes page lists public-use samples of
occupation and industry write-ins for ACS 2009, 2019 and 2024 (XLSX; 397 KB, 655 KB and 586 KB;
the 2024 file last modified 2026-10-07) and index editions 2000, 2002, 2010, 2016, December 2019
and 2022; the Census overview says index entries need multiple reports and are added "typically
twice a year". O\*NET release list (24.0 August 2019 to 31.0 August 2026; CC BY 4.0) and the Task
Statements and Emerging Tasks dictionaries (field names). OEWS table list (latest May 2025; May
2025 uses 2018 SOC and NAICS 2022; MB3 estimation since May 2021; May 2019 and 2020 use a hybrid
SOC; BLS "does not encourage the use of OEWS data for time-series analysis", FAQ F.1). Indeed
Hiring Lab repository README (CC BY 4.0).

**Read at the assembly dry run (2026-11-07; docs/decisions.md 2026-11-07;
analysis/dryrun/assembly_real_layout.json).** The QCEW quarters, the ACS PUMS 2019 and 2024
person files and the OEWS May 2019 industry file were loaded by code
(`ailabor.analysis.p2_assembly_dry`) and only keys and shapes were printed: quarters per
industry code, duplicate keys, disclosure flags, window coverage, CPI coverage, replicate-weight
columns, code matches, missingness, unweighted person counts in the two S7 groups, and the number
of industry cells without released employment. No deviation, share, total, wage or
tech-industry share was computed or printed. The extension of the same day (inputs of S1–S4,
robustness 6–12, the placebo treatments and section 11) printed only coverage counts of the
exposure measures on the H1 units, OEWS May 2021 wage coverage, OEWS May 2025 code matches, the
Emerging Tasks rows, categories and Domain Source values by release (no text, no post-window
count), O\*NET 31.0 title coverage of the H2 half and the number of Eloundou Task IDs in 31.0.

**Read at the layout check (2026-11-05; section 0.1 step 2; docs/decisions.md 2026-11-05;
papers/p2_new_work/analysis/layout/LAYOUT.md).** Only what step 2 allows, by code
(`ailabor.analysis.p2_layout`): file, sheet and column names, row counts, missingness, codes and
code vintages, write-ins per occupation code, O\*NET update dates per occupation and the Domain
Source × release table; and documentation (the write-in files' Description sheets, the index
overviews, the ACS questionnaires' occupation questions, the 2018 PUMS occupation code list, the
PUMS data dictionaries). What it showed: the write-in samples have 9,860 (2009), 10,449 (2019) and
10,381 (2024) rows, no weights, codes in Census 2002 codes (2009) and 2018 PUMS codes (2019, 2024;
17 full Census codes in 2024), median 7–8 write-ins per code; 2009 "an initial sample of 10,000
records" coded by clerical coders, 2019 "an initial random sample of 11,000 records" coded by
clerical coders or autocoder, 2024 undocumented in the file. **Questionnaire change (4.1 threat):**
the 2019 and 2024 occupation questions are identical; the 2009 question ("What kind of work was
this person doing?", with other examples) differs from 2019's ("What was this person's main
occupation?"), inside the pre-trend window only; this is stated with every H1 and H3 result. Data
scientists (15-2051) have no PUMS code of their own (they sit in 1240 with mathematicians and
statisticians). Index editions: 30,664 to 34,539 rows; no convention for dropping location or
employer names is documented. O\*NET: Analyst-sourced statements are in Task Statements in every
release from 20.1 (4.2 said from 30.1; corrected 2026-11-05), and a further non-incumbent value, "Analyst -
Transition", from 25.1; AI/SME in Emerging Tasks from 29.3; 445 occupations have an update dated in
the post window, 812 in the pre window, 273 both, none dated December 2022. QCEW: software
publishers are 5112 to 2021Q4 and 513210 from 2022Q1 with no dual-coded quarter. ACS PUMS:
3,239,553 (2019) and 3,422,888 (2024) person rows, 530 OCCP codes. None of this is an outcome; no
rule below was set from it, except where the text already said the layout would supply it
(code fields and vintages, the Domain Source exclusion rule of 4.2).

**Rater validation (2026-11-08/09; docs/decisions.md 2026-11-08 and 2026-11-09;
papers/p2_new_work/analysis/rater/VALIDATION_RESULTS.md).** Both raters rated all 9,689
Eloundou-rated existing tasks of the 461 held-out occupations (none in H2's half), and the two
frontier models a seeded 300 of them. Seen: agreement with the human labels (Qwen3.5 modal κ3
0.451, agreement 0.685, κE1 0.306, occupation Spearman 0.901; gpt-oss modal under the 2026-11-09
missing rule κ3 0.397, 0.636, 0.297, 0.893, and 0.399 on the 9,405 items with all three wordings
under the superseded rule; on the 300, Astra 0.433, Fable 0.418), label shares, wording agreement,
κ by task type, mean occupation β (human 0.301; Qwen3.5 0.254, slope 0.86 on the human β; gpt-oss
0.338, slope 1.00), the rater-minus-human tilt by SOC major group, gpt-oss's 284 tasks (2.93%)
with a multi-label answer on the third wording, the GPT-4-label lineage check (4.4) and the
determinism digests. The missing-label rule and the level calibration of 4.4 were decided after
these were seen (author, 2026-11-09). They are facts about existing, held-out tasks: no Paper 2
item was rated, and no new task or title was read.

### 0.3 Not seen

No ACS write-in title and no index title has been read: the write-in files and index editions were
opened only by the layout code of 0.1 step 2. No O\*NET task text from releases 28.0–31.0 and no
Emerging Tasks text, apart from the few example rows printed in the O\*NET data dictionaries
(section 0.2), no OEWS value after May 2021 (and none before it except what Paper 3 used; the OEWS
files are not yet pulled), no QCEW value, no ACS PUMS value, no postings data, no rating of any
new task or title, no new-title or new-task count.

## 1. Question, scope and estimands

**Question (program_plan.md, Paper 2).** Which new job titles and tasks have appeared since 2019,
which occupations generate them, and is the new work itself less exposed to AI than the work it
joins? Of the new work, how much needs a human because of institutions or preferences rather than
cost?

**Program role.** The paper supplies the flagship's reinstatement rates by exposure (ν; section
10.6 [Q11]) and the exposure of destination work for Paper 3's switch strand. It does not estimate
the hazard that new work becomes automatable; the flagship computes that from Paper 1.

**Software focus (author decision, given for this draft).** The main software group is SOC
15-1252 software developers, 15-1251 computer programmers and 15-1253 software quality assurance
analysts and testers. SOC 15-1221 computer and information research scientists and 15-2051 data
scientists are reported separately (OEWS). Industries: NAICS 5415 computer systems design and
related services and software publishers (5112 in NAICS 2017; 513210 in NAICS 2022), with 518
(data processing, hosting; computing infrastructure in NAICS 2022) as related.

**Estimands.**
- β<sub>1</sub>: the change, from the 2019 to the 2024 write-in sample, in the exposure gradient of
  the rate at which an occupation's reported job titles are new (log rate ratio per sd of
  exposure).
- θ: the mean difference in AI exposure between new tasks (O\*NET updates after 2022) and the
  existing tasks of the same occupations, rated with the same rubric by the same rater.
- β<sub>3</sub>: the change in the software group's new-title rate beyond what its exposure
  predicts.
- β<sub>4</sub><sup>emp</sup>, β<sub>4</sub><sup>wage</sup>: the software group's change in log
  employment and log real mean wage, May 2019 to May 2025, beyond what its exposure and its own
  pre-2019 trend predict.

None is the causal effect of AI alone (section 6.5); each is a change across the ChatGPT release
in a gradient or a group, with its identifying assumption stated.

## 2. Hypotheses, margins and decision rules

All tests are two-sided. No direction is presumed: more new work in exposed occupations, less, or
no difference are equally reportable; so are new work that is more, less or equally exposed, and a
software group that gained, lost or held its place (HANDOFF decision 1).

**Confirmatory: H1 and H2. Secondary: H3, H4a, H4b** (author decision 2026-10-28, Q1). **No-power
statement for H3 and H4, stated before any result:** with one treated group of three occupations,
their provisional MDEs (section 12) are about five (H3) and six to twelve (H4) times their margins,
so an inconclusive label is expected even if the true change equals Δ. Their estimates, intervals
and placebo distributions are reported in full; their labels are secondary labels.

| | Estimand | Null | Δ (source) [Q4] | Data | How it can fail |
|---|---|---|---|---|---|
| H1 generation | β<sub>1</sub>, log rate ratio of new titles per sd of exposure, 2024 vs 2019 | β<sub>1</sub> = 0 | log 1.25 ≈ 0.223 (design benchmark: a quarter more or less new work per sd of exposure; no published elasticity on this scale was found; decided by the author 2026-10-28 [Q4]) | ACS write-in samples | The 90% interval lies inside ±Δ: exposure did not tilt new-title creation after 2022 |
| H2 durability | θ, exposure (beta scale 0–1) of new tasks minus existing tasks, within occupation | θ = 0 | 0.10 (design benchmark from the pre-2022 exposure distribution: half the cross-occupation sd of Eloundou human beta, 0.21; about the move from the median occupation to the 70th percentile) | O\*NET task statements, rated | The interval lies inside ±0.10: new tasks are about as exposed as the old ones (new work offers no shelter); or it lies above +0.10: new work is more exposed |
| H3 software titles (secondary) | β<sub>3</sub>, log rate ratio | β<sub>3</sub> = 0 | log 1.25 (same scale as H1) | ACS write-in samples | Interval inside ±Δ: software produced new titles at the rate its exposure predicts |
| H4a software jobs (secondary) | β<sub>4</sub><sup>emp</sup>, log points | 0 | 0.05 (≈ 85,000 jobs, ≈ $9.9 billion a year of wage bill at May 2021 levels; design benchmark without an external source, decided by the author 2026-10-28; the pre-2022 trend is not computed before the freeze [Q4]) | OEWS | Interval inside ±0.05 |
| H4b software wages (secondary) | β<sub>4</sub><sup>wage</sup>, log points | 0 | 0.03 (≈ $6.0 billion a year at May 2021 levels; design benchmark without an external source, decided by the author 2026-10-28: a 3% real change in pay [Q4]) | OEWS | Interval inside ±0.03 |

**Decision rule for each H (labels as a column, never the headline; ES rule 8).** α = 0.05,
Holm-adjusted over the confirmatory family H1, H2 (section 7). H4a and H4b get the same three
labels as a secondary family, with Benjamini–Hochberg q-values at 10% in place of Holm, as for the
other secondary families. **H3 is descriptive** (fallback of the author's decision of 2026-11-01,
triggered by the dry-run re-check of 2026-11-02 under the power rule proposed in
dryrun/DESIGN.md 10.1, confirmed by the author on 2026-11-02; D-2.5): its estimate, 90% and 95%
randomisation intervals, raw p-value and placebo distribution are reported without a label and
outside the BH family:
- *Detected:* adjusted p < 0.05 (secondary: q < 0.10); reported with its sign, whichever it is.
- *No difference of practical size:* the 90% interval lies inside (−Δ, +Δ) (two one-sided tests at
  5%).
- *Inconclusive:* neither; reported as such, never as "no effect".

Every result leads with the point estimate, its 90% and 95% intervals, the raw and adjusted
p-values (Holm for H1–H2, BH for H3–H4), Δ with its source, the interval's position relative to 0 and ±Δ, and the MDE and power
at Δ from the dry run.

**How the paper's central claim can fail.** The program's reinstatement story needs exposed work
to generate new work (H1 positive) and that new work to be less exposed (H2 negative). If H1 is
*no difference of practical size* or negative, AI exposure is not creating new work where it
displaces; if H2 is *no difference of practical size* or positive, new work is no refuge, and the
flagship's reinstated tasks must carry the same automation hazard as the old ones. Both outcomes
are reported with the same prominence as their opposites.

## 3. Data

### 3.1 Sources, licence and access

No source below needs an account, payment or registration. Nothing has been downloaded for Paper 2
yet (section 0.3).

| Source | Use | Access | Version | Licence / redistribute | Status |
|---|---|---|---|---|---|
| Census public-use samples of occupation and industry write-ins, ACS 2009, 2019, 2024 | New titles (H1, H3; pre-trend from 2009) | www2.census.gov `pub-io-write-ins-acs{2009,2019,2024}.xlsx`, no login | 2024 file modified 2026-10-07; 2019 file 2024-04-25; 2009 file 2017-09-14 | US government work, public domain; cite Census | Not downloaded. Sampling design, fields and size undocumented on the page [layout; Q3] |
| Census Alphabetical Index of Occupations, editions 2002, 2010 (2013 file), 2016, December 2019, 2022 | Reference lists of known titles | www2.census.gov, no login | as listed | Public domain | Not downloaded |
| Census 2018 occupation code list and crosswalk; 2010↔2018 Census code crosswalk | Codes across samples | census.gov | already pulled for Paper 3 (`occ_crosswalks`) | Public domain | Pulled |
| O\*NET database releases 20.1 to 31.0 (Task Statements, Emerging Tasks, Occupation Data, Task Ratings) | New tasks (H2, S1); task dates and domain source | onetcenter.org text zips, no login | 31.0 (August 2026) is current; 22.0, 26.1, 27.2 already pulled | CC BY 4.0 | Partly pulled (pre-2023 only) |
| Eloundou et al. GPTs-are-GPTs labels | Treatment; rater validation set | GitHub, commit 0471612 | as Paper 3 | MIT | Pulled |
| Felten–Raj–Seamans AIOE; Brynjolfsson–Mitchell–Rock SML; Webb (2020) | Alternative and independent exposure measures; AIOE as pre-generative placebo | as Paper 3 | as Paper 3 | AIOE: none stated (ask); SML: CC BY 4.0; Webb: none stated (ask) | Pulled |
| BLS OEWS national, May 2013, May 2019 (and MB3 research estimates if they cover 2019 [Q6]), May 2025; hybrid-structure file for 2019–2020; national industry-specific May 2019 and May 2025 | H4; employment weights; tech-industry share of each occupation | bls.gov, no login | May 2025 latest | Public domain | Only May 2021 pulled |
| BLS QCEW national private, NAICS 5415, 5112/513210, 518, 54, total private, quarterly 2010Q1 to latest | Secondary S5 (industries) | QCEW open data CSV files, no login | latest at freeze | Public domain | Not pulled |
| Census ACS 1-year PUMS 2019 and 2024 (person file, Census site, not IPUMS) | Who works in the software group and in high-exposure occupations: age, education, sex, region (S7); 80 replicate weights | census.gov FTP, no login | 2024 1-year (released 2025) | Public domain | Not pulled. IPUMS USA would need the author's IPUMS registration for that project; not used [Q10] |
| CPI-U NSA (FRED CPIAUCNS) | Deflator | FRED | pulled for Paper 3 | Public domain | Pulled |
| Indeed Hiring Lab `job_postings_tracker` (postings index by occupational category) | Descriptive context only (Q7) | GitHub, no login | weekly refresh | CC BY 4.0 | Not pulled |
| Title-level postings (Lightcast, Revelio, LinkedIn) | Not used | — | — | Commercial licences | The plan's "new titles in postings" has no free title-level source (DI §3) [Q7] |
| ACS full write-in text | Not used | FSRDC only (RC) | — | Restricted | Out of scope; the public-use samples replace it [Q2] |
| LLM used as the exposure rater for new work | Section 4.4 | pinned open-weight models run locally on the Spark GPU [Q8] | Qwen3.5-122B-A10B (primary), gpt-oss-120b (check); GGUF sha256 pinned 2026-11-07 (rater/pins.json) | Apache 2.0 (both) | Pinned; validated 2026-11-08/09 (4.4); weights deleted after the runs and re-downloaded by hash to rate |

**Permissions.** No new source lacks a licence; the existing rows for AIOE and Webb in
docs/permissions.md are extended to Paper 2 in this PR, and the Census, BLS, O\*NET and Indeed
terms are listed under "attribution or conditions only". If Q7 or Q11 brings in Autor et al.'s
replication files, their licence is checked first and a row is added if none is stated.

### 3.2 Units and code vintages

- **ACS write-ins:** Census occupation codes. The 2019 and 2024 ACS both use the 2018 Census
  occupation codes [layout: confirm the coded field and its vintage]; 2009 uses the 2002 codes and
  is mapped to 2018 codes with the Census crosswalk, many-to-many splits allocated by 2019 ACS
  employment shares (ES: classification breaks), with the allocation carried into the pre-trend's
  uncertainty by resampling the allocation (section 8).
- **O\*NET:** O\*NET-SOC 2019 taxonomy (releases from 25.1) and the 2010 taxonomy before; the O\*NET
  crosswalk links them. Exposure attaches on O\*NET-SOC directly.
- **OEWS:** 2018 SOC from May 2021; the 2019 hybrid structure combines some codes. The software
  group is defined as an aggregate (15-1251 + 15-1252 + 15-1253, which in the hybrid includes
  15-1256 developers and testers combined [layout: confirm in oes_2019_hybrid_structure.xlsx]), so
  the group is comparable even where its parts are not. **For H4 the group is the strict
  consistent unit (author decision 2026-11-05):** the link 2010 15-1199 → 2018 15-1253 (testers
  came partly out of "computer occupations, all other") widens it to 9 codes in May 2013, 7 in May
  2019 and 13 in May 2025 (layout/LAYOUT.md, OEWS section), disclosed with every H4 result. The
  placebo-date unit (May 2007, 2013, 2019) is narrow by construction. **Disclosure:** by May 2021
  employment (the exposure weights, not an outcome) only 36% of the strict unit is software
  occupations (15-1251, 15-1252, 15-1253: 1.71 of 4.68 million); the rest is mainly 13-1199
  business operations specialists, all other (1.03 million), 13-1082 project management
  specialists (0.74 million), 11-9199 managers, all other (0.50 million) and 15-1299 computer
  occupations, all other (0.37 million). The strict unit stays the record; the narrow
  software-only unit is a preregistered robustness check (section 9, item 15; author decision
  2026-11-06). For H4, all occupations are aggregated to
  the finest set that is consistent across May 2013 (2010 SOC), May 2019 (hybrid) and May 2025
  (2018 SOC); the crosswalk is built from the BLS structure files before any value is read.
- **Exposure on each unit:** Eloundou human beta, aggregated from O\*NET-SOC to SOC and to Census
  codes as employment-weighted means with OEWS May 2021 weights, as in Paper 3
  (ailabor.build.exposure).

## 4. Measuring new work

### 4.1 New titles (H1, H3)

- **Title normaliser (fixed in code before the freeze).** Lower case; strip punctuation and
  parenthetical text; expand a fixed list of abbreviations (sr → senior, mgr → manager, eng →
  engineer, dev → developer, qa → quality assurance, ml → machine learning, ai → artificial
  intelligence, …); drop seniority and grade words (senior, junior, lead, principal, staff,
  associate, trainee, I/II/III/IV, 1–4) and location or employer names where the index convention
  drops them; singularise the last word. The list is in `config/p2_prereg.yaml`; unit tests on
  synthetic titles (section 13).
- **Reference index R(t) [Q5, decided 2026-10-28 as proposed].** The latest Alphabetical Index of Occupations edition
  published before the sample year: 2009 sample → 2002 index; 2019 sample → 2016 index
  (September 2016); 2024 sample → December 2019 index. The 2022 index is not used for the 2024
  sample because it was updated with responses up to its 2024 file date and could contain the
  titles the 2024 sample reports.
- **New title.** A write-in whose normalised title matches no normalised title in R(t), in any
  occupation code (primary). Robustness: (a) fuzzy match, rapidfuzz `token_set_ratio` ≥ 90
  counts as a match; (b) both 2019 and 2024 samples measured against the same 2016 index; (c)
  matching within the write-in's own occupation code only; (d) the definition of Autor, Chin,
  Salomons and Seegmiller (2026, NBER w34986): each write-in is linked to its closest title in R(t)
  within its own occupation code, and counts as new work if that title is absent from the index
  edition before R(t) (2010 for the 2019 sample, 2016 for the 2024 sample) and the match score
  passes their threshold (0.5 on their scale; the rapidfuzz equivalent fixed at layout before
  outcomes); (e) an occupation-level count of titles in the 2022 index that are absent from the
  December 2019 index, related to exposure in a cross-section (the Census's own list of titles
  added in 2019–2022; flagged because the 2022 index may contain 2024-sample responses). (d) and
  (e) are robustness only, never primary (author decision 2026-10-28, prior-art audit).
- **Counts.** k<sub>o,t</sub> new titles and n<sub>o,t</sub> write-ins with a valid title in
  occupation o and sample t. Blank, illegible and "same as above"-type entries are dropped by a
  fixed rule; their count by sample is reported.
- **AI-related title (S2).** A fixed keyword list (artificial intelligence, AI, machine learning,
  deep learning, LLM, large language model, prompt, generative, GPT, chatbot, neural network, data
  annotation, model training, MLOps), matched as whole words after normalisation; in
  `config/p2_prereg.yaml`.
- **Threat: questionnaire changes.** Martin-Caughey (Census SEHSD-WP2023-28, September 2023), using
  ACS write-ins 2011–2021, finds "little change in similarity" of titles within occupation but that
  "similarity is highly sensitive to changes in the survey questionnaire". A change in the ACS
  occupation questions or instructions between the 2019 and 2024 samples (or 2009 for the
  pre-trend) could change how titles are written and so the new-title rate. At layout, the ACS
  questionnaires for those years are compared (documentation, not data); any change is listed in
  section 0.2 and stated with every H1 and H3 result. The occupation effects and sample effects of
  6.1 absorb a change that moves all occupations alike, not one that differs by occupation
  (author decision 2026-10-28, follow-up search).

### 4.2 New tasks (H2, S1)

- **Update events.** An occupation's tasks are updated when its Task Statements carry a new Date.
  For each occupation, the update events and their dates are read from releases 20.1–31.0 (layout
  only before the freeze).
- **Windows.** Pre: updates dated January 2016 to November 2022. Post: updates dated January 2023
  or later (through release 31.0, August 2026). Updates dated December 2022 are excluded (the
  ChatGPT release falls in that month). **The last release is fixed by number: 31.0**, current as
  of 2026-10-28; the freeze pins it, and a later release enters only as a planned look (section 15)
  (author decision 2026-10-28, follow-up search).
- **New task [Q9, decided 2026-10-28 as proposed].** Primary: a statement in an update whose highest similarity to any
  statement of the same occupation in the release immediately before the update is below a fixed
  threshold (rapidfuzz `token_set_ratio` < 80) and that is sourced from incumbents
  (Domain Source "Incumbent"), as the plan requires. Robustness: O\*NET's own Emerging Tasks file, category "New",
  incumbent-sourced (dated and tagged by O\*NET, but small: 328 rows in 30.3 per DI, 338 in 31.0
  per its data dictionary).
- **AI-mention flag (fixed at the freeze, before any rating is read).** A task statement is
  flagged if its text, lower-cased with punctuation stripped and "ai" expanded as in 4.1,
  contains any of these whole words or phrases: artificial intelligence, machine learning, deep
  learning, LLM, LLMs, large language model, large language models, generative, GPT, GPTs,
  ChatGPT, chatbot, chatbots, neural network, neural networks, natural language processing,
  computer vision, prompt engineering, data annotation, model training, MLOps; and "ML" (machine
  learning) only as an uppercase whole word in the original text, so "mL" and "ml" (millilitres)
  are never flagged (plurals added and the lower-case "ml" expansion replaced by the uppercase
  rule; text fix before the freeze, author decisions 2026-10-29 on PR #90). **This is the one list for AI statements in H2:** it replaces the earlier AI-tool rule
  (the 4.1 list applied to task text) (author decision 2026-10-28, follow-up decisions on PR #77). It is the 4.1 title list with "prompt" narrowed to "prompt engineering" (in task text
  "prompt" usually means "timely") and three terms added (ChatGPT, natural language processing, computer vision). The rule is keywords only, with no
  LLM classifier, so it is deterministic. The list is stored in `config/p2_prereg.yaml` and frozen
  with the tag; flags are computed and their counts logged before any rating is read, and the list
  is never changed afterwards.
- **θ with and without AI-mention statements.** **Primary: θ excluding flagged statements**, as
  the approved text planned (statements naming AI are mechanically exposed): flagged new statements
  are dropped with the two comparators drawn for them, and any flagged comparator is dropped;
  nothing is redrawn. **Secondary: θ on all new statements** that meet the sample rule, flagged or
  not (author decision 2026-10-28, follow-up decisions on PR #77). The comparison of the two separates
  new work *about* AI (Harris 2026: four-fifths of new duties in AI-using occupations are "work on
  AI itself", and a rater using the Eloundou rubric may score such statements as exposed for a
  mechanical reason) from new work *beside* AI. The secondary sits **outside the Holm family** of H1 and H2
  and outside the BH families (section 7). It is reported in full beside the primary (estimate,
  90% and 95% intervals, raw p, position relative to 0 and ±0.10, N), and it never replaces the
  primary or its label. Flagged new statements are also described on their own (count, mean rated
  exposure with interval) (author decision 2026-10-28, follow-up search).
- **Sample by named Domain Source values; LLM-drafted and non-incumbent statements.** O\*NET has
  used ChatGPT to propose candidate tasks that analysts and experts then validated (drone tasks for
  55 occupations, May 2025 report). H2's new-task sample is the statements whose Domain Source is
  **"Incumbent"**. Excluded from H2, and reported separately (rated in the same way):
  "**Occupational Expert**"; "**Analyst**", which appears inside the rated Task Statements file in
  every release from 20.1 (layout check 2026-11-05; the earlier text said from 30.1, text fix by
  author decision 2026-11-05); "**Analyst - Transition**", found at the layout check in Task
  Statements from release 25.1; "**AI/SME**", which appears in Emerging Tasks from release 29.3 (May
  2025); any other non-incumbent value the layout table finds; and statements on the drone
  report's list. At the layout step, before any rating, every Domain Source value is tabulated by
  release, 2019–2026 (24.0 to 31.0), for Task Statements and Emerging Tasks (section 0.1, step 2)
  (author decision 2026-10-28, prior-art audit; Domain Source values named and the table extended
  to 2019–2026 (author decision 2026-10-28, follow-up search)).

### 4.3 Comparator for H2

For each new task, two existing tasks of the same occupation, drawn at random (seed fixed in the
config) from the statements of the release immediately before the update, stratified by Task Type
(Core, Supplemental) in proportion to that release. Comparators are drawn from all existing
statements; for the primary θ, flagged comparators are dropped as in 4.2; the secondary θ keeps
them (author decision 2026-10-28, follow-up decisions on PR #77) (author decision
2026-10-28, follow-up search).

### 4.4 Rating exposure of new work (the rater) [Q8]

The plan requires the same rubric for new work as for the treatment, and guards against
look-ahead. A model built after 2022 knows what later models can do, so its ratings of tasks are a
post-2022 measure; this is recorded in docs/decisions.md as CLAUDE.md requires, and the measure is
an **outcome**, never a treatment.

- **Rubric.** Eloundou et al.'s E0–E2 exposure rubric (arXiv 2303.10130, appendix A.1) verbatim,
  with the instruction used in Paper 3's validation: rate the model the rubric describes (2023,
  about 2,000 words of input), not today's models. E3 folds into E2. Score on the beta scale:
  E0 = 0, E1 = 1, E2 = 0.5.
- **Blind and same rater.** New and existing tasks are shuffled together; the rater sees only the
  occupation title and the task text, never whether the task is new.
- **Raters (author decisions 2026-11-07 and 2026-11-09).** **Primary: Qwen3.5-122B-A10B**
  (unsloth GGUF UD-IQ4_XS), non-thinking, its output constrained by a llama.cpp grammar to E0, E1,
  E2 or E3, with the model card's non-thinking sampling (temperature 0.7, top_p 0.8, top_k 20,
  presence penalty 1.5), at most 8 tokens, seed 20261105. **Check: gpt-oss-120b** (ggml-org GGUF,
  MXFP4), reasoning effort medium, temperature 1.0, top_p 1.0, at most 6,144 tokens, no grammar,
  seed 20261105; it rates every item the primary rates and is reported beside it (for H2,
  robustness 8). These settings were fixed before any validation output was seen (config
  `rater.generation`; they supersede the temperature-0 block of prompts.yaml). **GPT-6 Astra and
  Claude Fable 5.1**, scored by chat on a seeded 300-item subset of the validation set, are
  **exploratory**: they appear in the validation report only and rate no Paper 2 item.
- **Label of one call.** The final answer (never the reasoning) gives a usable label if it holds
  exactly one distinct label E0–E3. A call cut at its token limit, or whose answer has no label or
  two or more distinct labels, has no usable label. Nothing is resampled.
- **Primary score: the modal label across three fixed prompt wordings of the primary model.**
  **Missing-label rule (author decision 2026-11-09):** the mode is taken over the wordings that
  produced a usable label; with no mode among them (three different labels, or two that differ),
  the label of the first usable wording is used, as the first-wording fallback already did; **an
  item is missing only if no wording gives a usable label.** Missing items are counted and
  reported. This replaces the rule of 2026-11-07, under which an item with any missing wording had
  no label. The check rater's modal label is formed the same way. Secondary: the check rater (ES:
  generated regressors; LLM scores re-scored with several prompts and models, dispersion
  reported).
- **Validation before the freeze (done 2026-11-08/09; results in section 0.2).** On existing tasks
  of a random half of O\*NET occupations (seeded) that is **excluded from H2's sample**: all 9,689
  Eloundou-rated tasks of the 461 held-out occupations. Agreement with Eloundou et al.'s human
  labels: Cohen's κ and raw agreement (three categories; E1 vs not), and occupation-level Spearman
  of the beta score. Reported whatever it shows; no threshold changes the primary rater, as in
  Paper 3 (Q8).
- **Label noise and determinism (author decision 2026-11-09).** With these sampling settings the
  ratings are not bit-reproducible. The measured label noise of each rater is the spread across its
  three wordings, reported with every rated result (validation: the three wordings agree on 78.4%
  of tasks for Qwen3.5, pairwise κ 0.68–0.83, and on 64.3% for gpt-oss, κ 0.56–0.66). The 200-item
  rerun inside each validation run found differences for both models, but only a digest of
  (item, modal label) was kept, so their size is not quantified; this is reported as is. **From
  then on, every rerun saves both passes' item-level labels** (item id, label per wording, raw
  answer, finish reason, modal label) beside its digest, and the share of items with the same
  modal label is reported (`p2_rater.determinism_record`).
- **Level calibration (preregistered sensitivity; author decision 2026-11-09).** **Raw rater
  labels are primary.** The raters do not sit on the human level everywhere (validation: Qwen3.5's
  occupation β has slope 0.86 on the human β and is below it in most SOC major groups; gpt-oss is
  above it in most). The sensitivity maps rater scores to the human scale separately by SOC major
  group g (the first two digits of the O\*NET-SOC code). For each rater, on the validation set,
  across the validation occupations o of group g (one observation per occupation, unweighted):

  ```math
  \bar h_{o} = a_{g} + b_{g}\,\bar r_{o} + e_{o}
  ```

  h̄<sub>o</sub> is the mean human beta score of the occupation's validation tasks (E3 folded into
  E2) and r̄<sub>o</sub> the mean beta score of the same rater's modal labels on the same tasks;
  OLS. **Small groups are pooled:** a group with fewer than 10 validation occupations (in the
  held-out half: SOC 21, 23, 31, 35, 37 and 45, 38 occupations in all; SOC 23 has 3), a group with
  no validation occupation, and a group whose estimated b<sub>g</sub> is not positive use the map
  (a, b) estimated the same way on all 461 validation occupations. Each rater has its own map, from
  its own validation labels. A rated item i of an occupation in group g gets the calibrated score
  x̃<sub>i</sub> = a<sub>g</sub> + b<sub>g</sub> x<sub>i</sub>, not clipped to [0, 1].
  - **Which results.** Every level-based result is reported both ways, the calibrated one
    computed exactly as the raw one with x̃ in place of x: H2's θ, primary and secondary (6.2; the
    occupation effects absorb a<sub>g</sub>, so θ moves only through b<sub>g</sub>), H2's
    robustness 7 and 8 (in 8's version with Eloundou human labels for the comparator, only the
    rated new tasks are calibrated), θ's restatement in section 11, the mean rated exposure of
    flagged and non-incumbent statements (4.2) and S3 (titles, with the task-estimated map;
    labelled so). Ranking-based results, and results that do not use the beta level, are
    unaffected and reported once: the agreement statistics of this section, the author-subsample
    κ, and S4.
  - **Uncertainty.** The calibrated estimate's variance is its variance given the map (the raw
    result's method) plus the variance from estimating the map: 2,000 bootstrap draws of the
    validation occupations with replacement within each SOC major group (seed 20261110), the maps
    re-estimated on each draw and the result recomputed on the unchanged Paper 2 data. The two add
    because the validation half and the H2 half are disjoint sets of occupations. Intervals use
    the raw result's critical values.
  - **Reporting.** Beside the raw result, with the same statements (estimate, 90% and 95%
    intervals, raw p, position relative to 0 and ±Δ, N), outside the Holm family and the BH
    families; it never replaces the raw result or its label. The maps (a<sub>g</sub>,
    b<sub>g</sub>, occupations per group, which groups are pooled) are computed only in the guarded
    run after the tag and reported in full.
- **Limitation: the GPT-4-label lineage check (exploratory, specified 2026-11-08 before running).**
  Every rater agrees more with Eloundou et al.'s published GPT-4 labels than with their human
  labels. The difference κ3(GPT-4) − κ3(human), with 2,000-draw bootstrap 95% intervals, is +0.135
  [+0.119, +0.152] for Qwen3.5 (modal), +0.086 [+0.070, +0.102] for gpt-oss (modal; +0.085 under
  the superseded missing rule), and, on the 300 items, +0.058 [−0.041, +0.158] for GPT-6 Astra and
  +0.020 [−0.068, +0.115] for Fable 5.1, whose intervals include zero. The check cannot separate a
  judgement that LLMs share from exposure to the GPT-4 labels in training (nor from noise in the
  human labels: GPT-4 itself agrees with them at κ3 0.44). If it is exposure, it can bear on θ:
  the comparator tasks are existing O\*NET statements, many in Eloundou et al.'s published set,
  while the new tasks postdate it. This is stated with every H2 result.
- **Hardware [Q8, decided 2026-10-28].** The rating runs on the Spark GPU, which is shared with
  another project, **only when the author has confirmed that the GPU is free**; each run's start,
  end and the author's confirmation are logged (logs/, rater/runs.jsonl and docs/decisions.md).
- **Prompts and pins (frozen with the tag):** papers/p2_new_work/analysis/rater/prompts.yaml (the
  rubric verbatim as on the Paper 3 page, the added instruction, the three wordings, the S4
  prompt, the S3 title adaptation); repositories, revisions (Qwen3.5
  51eab4d59d53f573fb9206cb3ce613f1d0aa392b, gpt-oss 7200b74bea78b0a2964ef9f3897eefa401e890ff), file
  sha256, the llama.cpp commit and server flags in rater/pins.json and config `rater`.
- **Blinded author subsample after the freeze:** 150 items (75 new, 75 existing; seeded), rated by
  the author on the Paper 3 page (`ailabor.analysis.p3_validation`), κ against the rater reported.

### 4.5 Why a human is needed (secondary S4)

Each new and comparator task is classified by the same rater into one primary reason a human
does it now: **cost** (AI could do it but costs more), **institutions** (law, licensing, liability,
sign-off), **preferences** (clients or the public want a person), **presence** (physical or
in-person). Shares with intervals for new vs existing tasks; descriptive only. This is a separate
measure from Paper 6's mandate shares λ (program_plan.md, Paper 6).

## 5. Treatment: exposure

- **Primary:** Eloundou et al. human-rated beta, frozen at commit 0471612 (config/exposure.yaml;
  docs/decisions.md 2026-10-24), standardised to mean 0, sd 1 across occupations weighted by OEWS
  May 2021 employment, on each unit of section 3.2.
- **Reported alongside, all in one table and one figure:** Eloundou GPT-4 beta; the pre-2022-task
  recomputation; AIOE (also the pre-generative placebo); SML and Webb AI (independent sources).
  Webb software and robot exposure and RTI as placebo treatments (as Paper 3, A8).
- **Augmentation vs automation [Q11, decided 2026-10-28]:** no pre-2022 measure separates them;
  the split is exploratory, as in Paper 3 (A9).

## 6. Estimating equations and identification

### 6.1 H1: new-title generation

Poisson pseudo-maximum likelihood on occupation × sample counts, t ∈ {2019, 2024}:

```math
\mathbb{E}\left[k_{o,t}\mid n_{o,t}, E_o\right] = n_{o,t}\,\exp\!\left(\alpha_o + \tau_t + \beta_1\, E_o\,\mathbf{1}[t = 2024]\right)
```

α<sub>o</sub> occupation effects, τ<sub>t</sub> sample effects, log n<sub>o,t</sub> as offset
(pyfixest `fepois`; R fixest reference). With two samples this is a long difference in log rates
that keeps occupations with zero new titles (ES: counts, PPML; existence and separation checked:
occupations with zero new titles in both samples drop out of the occupation effects, and their
number is reported).

**Identifying assumption.** Absent generative AI, the exposure gradient of the new-title rate would
have changed from 2019 to 2024 as it did in a comparable earlier interval (strong parallel trends
in exposure intensity, Callaway–Goodman-Bacon–Sant'Anna; no selection on gains across exposure
levels). Level effects by exposure tercile are reported with the main estimate (ES: continuous
intensity).

**What β<sub>1</sub> includes (author decision 2026-11-01, D-2.9).** H1 has no software-group
term: it is the whole-economy exposure gradient. A change specific to the software group, which is
highly exposed, enters β<sub>1</sub> too. In the dry run a planted software effect β<sub>3</sub> = +1
moved β̂<sub>1</sub> by about +0.05 to +0.065 (−0.02 to −0.03 at −1, ±0.01 at ±Δ). This is stated
with every H1 result; H3 is the separate test of the group, and H1 is not re-estimated without it.

### 6.2 H2: durability

On new and comparator tasks i of occupation o (post window only):

```math
x_{i} = \gamma_{o} + \theta\,\text{New}_{i} + u_{i}
```

x<sub>i</sub> the rater's beta score; γ<sub>o</sub> occupation effects, so θ compares tasks within
occupation. OLS, CR3 by occupation (pyfixest `CRV3`), CR2 with small-sample df in the R
clubSandwich reference.

**What θ is.** A description of the content of new work under a fixed rubric, not a causal effect.
Its threat is rater bias that differs between new and old statements (newer wording, more
technical vocabulary); the blinded author subsample and the second model bound that. θ is also
reported on level-calibrated scores (4.4), beside the raw θ and outside the Holm family.

**Threats from what new work is about** (author decision 2026-10-28, follow-up search). Harris
(2026) finds that in the most AI-using third of occupations "four-fifths" of new posting duties are
"work on AI itself", and that "Genuinely new tasks that are not about AI remain rare". If O\*NET's
new statements follow, many name AI tools, and a rater using the Eloundou rubric may score them as
exposed because they name the technology; that pushes θ toward 0 or above for a mechanical
reason. The primary θ therefore excludes flagged statements, and the secondary θ on all new
statements (4.2) shows how much this matters (author decision 2026-10-28, follow-up decisions on PR #77). Harris also
finds that "Half of the new AI duties have no related task in their occupation's O\*NET list", so
O\*NET under-records AI-related new work: θ describes new work as O\*NET records it, not all new
work. **Comparison if θ ≈ 0:** Chen et al. (2026) find that the fall in the LLM exposure of posted
tasks in China is "chiefly a re-weighting across occupations rather than a rewriting of any
occupation's own task mix" (a fixed-occupation-weight counterfactual drifts +0.012). A θ inside
±0.10 is compared with that flat within-occupation task mix, stated now.

### 6.3 H3: the software group's new titles

Equation of 6.1 with a software term:

```math
\mathbb{E}\left[k_{o,t}\right] = n_{o,t}\,\exp\!\left(\alpha_o + \tau_t + \beta_1\, E_o \mathbf{1}[t=2024] + \beta_3\, S_o \mathbf{1}[t=2024]\right)
```

S<sub>o</sub> = 1 for the three Census codes of the software group (1010 computer programmers, 1021
software developers, 1022 software QA analysts and testers [layout: confirm codes]). Data
scientists (Census 1220 [layout]) and research scientists get their own β, reported separately.
Primary includes the exposure term; without it is robustness.

**Inference with three treated units** (ES: few treated clusters). Randomisation inference:
the software label is reassigned to every set of three occupations drawn from donors in the same
SOC major group plus a random 2,000 sets from all occupations [Q6], β<sub>3</sub> re-estimated,
and the p-value is the share of placebo |β<sub>3</sub>| at least as large. Intervals by test
inversion over a grid of β<sub>3</sub>. Cluster-robust SEs are shown but not used for the label.

**Placebo sets of comparable count (author decision 2026-11-01, D-2.5).** In the dry run, sets of
small occupations with few new titles made the placebo distribution far wider than the software
group's own sampling noise, so the test had no power. Placebo sets are therefore restricted to sets
whose summed 2019 new-title count lies within a factor 2 of the software group's own 2019 count
(k<sub>g,2019</sub>/2 ≤ Σ k<sub>o,2019</sub> ≤ 2 k<sub>g,2019</sub>): every qualifying same-major-group
set plus 2,000 random qualifying sets of all donors. The 2019 count is a pre-period outcome that
β<sub>3</sub> cannot move, so the interval still inverts exactly. The factor 2 was confirmed by the
author on 2026-11-02 (dryrun/DESIGN.md 10.3). Fallback fixed before the re-check: if the power rule of
dryrun/DESIGN.md 10.1 finds H3's power unusable, H3 is reported as descriptive (appendix A, D-2.5).

### 6.4 H4: the software group's jobs and wages (OEWS)

On consistent occupations o (section 3.2), non-overlapping pooled windows (May 2019 pools panels
from November 2016 to May 2019; May 2025 pools November 2022 to May 2025):

```math
\Delta y_o^{19\to25} = a + b\,E_o + c\,\Delta y_o^{13\to19} + \beta_4\, S_o + e_o
```

y = log employment (H4a) or log real annual mean wage (H4b, CPI-U May NSA); weights: May 2019
employment. The lagged long difference controls each occupation's own pre-2019 trend (May 2013
pools 2010–2013 panels, so the two pre windows do not overlap). β<sub>4</sub> is the software
group's deviation from what its exposure and trend predict. The software group enters as one
aggregated unit. Inference by randomisation over placebo groups of donor occupations with May 2019
employment at least 50,000, aggregated in threes as the software group is [Q6]. BLS discourages
time-series use of OEWS (FAQ F.1); non-overlapping windows and the MB3 question [Q6] are the
answers here, and the caveat is stated with every H4 result.

**The estimand includes an aggregation term (author decision 2026-11-01, D-2.6; dryrun/DESIGN.md
10.4).** Because the group enters as one aggregated unit, β<sub>4</sub> is the aggregate's
deviation from what the aggregate's exposure and lagged change predict. If the members' own
changes follow the equation, the aggregate still deviates by

```math
J_g = \mathbb{E}\log \sum_i s_i\, e^{a + b E_i + c\,\ell_i + e_i} - \left(a + b\,E_g + c\,\ell_g\right)
```

(s<sub>i</sub> the members' May 2019 employment or wage-bill shares, ℓ<sub>i</sub> their lagged
changes, ℓ<sub>g</sub> and E<sub>g</sub> the aggregate's), a Jensen term from aggregating members
with different trends and noisy changes. It is not caused by AI, cannot be computed from the real
data (it needs the members' counterfactual changes), and is stated with every H4 result; placebo
triples carry their own aggregation terms.

**Research scientists (S6) have no placebo-based inference (author decision 2026-11-06).** No
donor triple qualifies for 15-1221: three donors with May 2019 employment of at least 50,000
always sum to more than twice the group's employment, so the factor-2 size rule below leaves no
placebo set. Their H4 point estimate (with the HC1 se, shown) is reported without a randomisation
p-value or interval. The rule is not changed for any other group. In the stand-in layouts it is 0.005 and 0.043
(employment, residual sd 0.10 and 0.20) and 0.002 and 0.009 (wages); the dry run's H4 checks use
β<sub>4</sub> + J<sub>g</sub> as the truth (a reporting correction of 2026-11-02). The author kept this
estimand on 2026-11-02, with J<sub>g</sub> disclosed.

**Size-matched placebo triples (author decision 2026-11-01, D-2.6).** Placebo triples are restricted
to triples whose summed May 2019 employment lies within a factor 2 of the software group's
(G/2 ≤ Σ emp<sub>o,2019</sub> ≤ 2G); 2,000 random qualifying triples. The factor 2 was confirmed by
the author on 2026-11-02 (dryrun/DESIGN.md 10.5). In the dry run the test's size was 0.0615 in one
cell (employment, residual sd 0.20; band 4–6%) and its bias 2.4 Monte Carlo SEs in one of 20 cells;
both accepted by the author on 2026-11-02 and stated with H4's results. Fallback fixed before the re-check: H4a and H4b are
each reported as descriptive if the power rule of dryrun/DESIGN.md 10.1 finds its power unusable
(appendix A, D-2.6).

### 6.5 Threats common to all designs

- **Rate shock and tech correction (2022–23).** Hit software and other exposed professional work
  hardest. H4 adds, in robustness, each occupation's 2019 share of employment in NAICS 5415, 5112,
  518 (OEWS industry files) as a control in the long difference; S5 shows the industries
  directly. **Definition (author decision 2026-11-07):** the occupation's May 2019 national
  employment in NAICS 5112 (513210 in NAICS 2022), 5182 (518 in NAICS 2017) and 5415, from the OEWS
  May 2019 4-digit industry file, divided by its May 2019 all-industry employment; summed over a
  unit's May 2019 codes; an industry cell whose employment BLS does not release counts as 0 and
  the number of such cells is reported.
- **Software R&D tax treatment.** From tax years after 2021, US software development costs had to
  be amortised (IRC section 174 as amended in 2017); a 2025 law restored expensing for domestic
  R&D [unverified; to be checked before the freeze]. It falls on the same occupations and dates.
  Not separable from AI in this design; stated in every H4 result.
- **COVID (2020–21).** Inside the 2019→2024 and 2019→2025 intervals: new titles such as contact
  tracer, remote-work roles. The 2024 sample is three years after; the pre-trend uses 2009→2019,
  which has no pandemic. Robustness for H1 drops titles flagged by a fixed COVID keyword list.
- **Index updating.** A title enters the index only after repeated reports; the reference editions
  are fixed in advance by publication date (4.1).
- **Sample comparability.** If the 2019 and 2024 write-in samples were drawn differently (unknown
  until layout), the difference is documented and the n<sub>o,t</sub> offset absorbs size; a
  design difference that cannot be absorbed is a Q-item before the freeze [Q3]. **Layout
  (2026-11-05) and author decision 2026-11-05 (e):** the 2009 sample answers a different
  occupation question ("What kind of work was this person doing?") from 2019 and 2024 ("What was
  this person's main occupation?"; identical in both); the 2019 file was coded by clerical coders
  "or autocoder programs"; the 2024 file documents no sampling design. These are disclosed as
  limitations with every H1 and H3 result (the questionnaire change bears on the pre-trend only);
  the design is unchanged.
- **Bad controls.** No post-2022 outcome enters as a control (ES).

## 7. Inference and multiple testing

- **Clusters:** occupation (H1–H3 counts and tasks); SEs CR1 for PPML (CR3 is not available for
  `fepois`), CR3 for OLS (H2); R references fixest and clubSandwich.
- **H1's p-value of record (author decision 2026-11-01, D-2.8; statistic changed by the author
  on 2026-11-05, before any real outcome):** the regression covers the population of
  occupations, so the randomisation p-value permuting E<sub>o</sub> across occupations (999
  draws; ES: design-based uncertainty) is H1's p-value for the label and the Holm family. The
  statistic is **studentised**: each fit's coefficient is divided by its own CR1 standard error,
  and the observed |t| is compared with the permuted |t\*| (Janssen 1997; Chung and Romano 2013;
  DiCiccio and Romano 2017). The raw-coefficient permutation of D-2.8 over-rejected on the real
  layout (7.5–9.2% in the clean null cells) because the information-weighted variance of E is
  0.81 against 1.06 unweighted (dryrun/PERMUTATION_DIAGNOSIS.md); its p-value on the same draws is
  shown, not of record. The CR1 p-value is shown beside it. The CR1 90% and 95% intervals are reported with the
  coverage the dry run measured for them on the layout (on the stand-in layout: 0.918–0.933 in the
  large layout, 0.934–0.954 in the small one; the dry run on the real layout supplies the number
  quoted in the paper). The permutation test was conservative in the large stand-in layout (size
  0.025–0.038), which is accepted and stated.
- **Confirmatory family:** H1 and H2. **Holm** over the two raw p-values (they come from different
  data and estimators, so Romano–Wolf's joint resampling is not available; Holm is valid under any
  dependence).
- **Secondary families,** each Benjamini–Hochberg at 10%: H4a, H4b (the software family, with
  its no-power statement, section 2; H3 left it as descriptive, D-2.5); S1–S3; the exposure-measure comparison;
  S5 industries; heterogeneity.
- **θ on all new statements, AI-mention statements included (4.2):** a secondary estimate of H2 (author decision 2026-10-28, follow-up decisions on PR #77), outside the Holm family
  and outside every BH family; no adjustment; reported in full beside the primary θ (author
  decision 2026-10-28, follow-up search).
- **Repeated looks:** section 15.

## 8. Pre-trends, placebos and pretests

- **H1 pre-period (2009 → 2019).** The same PPML on the 2009 and 2019 samples gives
  β<sub>1</sub><sup>pre</sup>, scaled to a five-year interval. Rambachan–Roth-style relative
  magnitude: the H1 interval widened by M̄ · |β<sub>1</sub><sup>pre</sup>| with M̄ = 1 primary,
  0.5 and 2 reported. The 2009 → 2018-code allocation is resampled (50 draws) and its variance
  added.
- **Gate, fixed now (as Paper 3 §9):** if β<sub>1</sub><sup>pre</sup> has raw p < 0.05 and the
  M̄ = 1 interval includes zero, H1 is worded as descriptive, not causal. The numbers are
  identical in both branches; only the wording changes; both are shown (ES rule 3a).
- **H4 placebo date.** The equation of 6.4 with May 2013 → May 2019 as the outcome and May 2007 →
  May 2013 as the lag (2000 SOC to 2010 SOC crosswalk), β<sub>4</sub><sup>placebo</sup> reported.
- **Placebo treatments** (no reason for a 2022 break): Webb robot exposure, RTI, AIOE (with the
  0.88 correlation caveat).
- **Pretest that selects a model (S5 only).** For each QCEW industry series, ADF and KPSS with a
  trend on 2010Q1–2019Q4 log employment pick between a trend-stationary extrapolation and a random
  walk with drift. Both branches are always reported side by side, and neither is a headline
  (author decision 2026-11-01, D-2.7): the pretest's result and the branch it would pick are
  reported with them. In the dry run the pretest recognised the trend-stationary process in only
  17–20% of replications, and the matching branch's 95% interval covered 78–87%; both are stated
  with S5. The weaknesses (40 quarterly points, low power near unity, pretest bias) are stated; the "does
  the pretest matter" rule of ES 3a(4) uses S5's Δ (5% of employment).

## 9. Robustness (all reported)

1. Fuzzy title matching (4.1a). 2. One reference index for both samples (4.1b). 3. Within-code
matching (4.1c). 4. Drop COVID-keyword titles. 5. H1 and H3 unweighted by sample design (if the
layout shows weights exist [layout]). 6. O\*NET Emerging Tasks as the new-task source, or the diff
rule, whichever is not primary (Q9). 7. H2 with Core tasks only. 8. H2 with the second rater model;
with Eloundou human labels for the comparator (different raters; flagged). 9. H3 and H4 without
the exposure term. 10. H4 with the tech-industry share control (the May 2019 share of 6.5, as a
covariate in the long difference, all three groups; author decision 2026-11-07). 11. H4 using OEWS May 2024 (pooled
2021–24, partly pre) as the end point, labelled overlapping. 12. All alternative exposure measures
(section 5). 13. H1 with the Autor–Chin–Salomons–Seegmiller definition of new work (4.1d). 14. The
2022-index additions by occupation against exposure (4.1e) (author decision 2026-10-28, prior-art audit). 15. H4 with the
narrow software-only unit (May 2013: 15-1131, 15-1132, 15-1133; May 2019: 15-1251, 15-1256; May
2025: 15-1251, 15-1252, 15-1253), dropping the 2010 15-1199 → 2018 15-1253 link for this group
only; the strict unit's other codes leave this run, and the lag's measurement error is disclosed
(author decision 2026-11-06).

## 10. Secondary and exploratory analyses

1. **S1, new-task generation (corroborates H1):** for occupations with updates in both windows,
   the share of new tasks per update regressed on E × post, occupation FE, update-year FE; for all
   updated occupations, a cross-section by window.
2. **S2, AI-related titles:** share of 2024 write-ins with AI keywords by exposure tercile and in
   the software group; 2019 for comparison.
3. **S3, exposure of new titles:** the rater applied to titles (a title-level adaptation of the
   rubric: "the typical tasks of a person with this title"), new vs existing titles of the same
   occupation, as H2.
4. **S4, why a human** (section 4.5).
5. **S5, software industries (QCEW):** log employment and log real average weekly wage for NAICS
   5415, software publishers and 518, quarterly with quarter-of-year effects (NSA, ES:
   seasonality), deviation in 2023Q1–latest from the 2015Q1–2019Q4 extrapolation (section 8
   pretest), with HAC intervals (Newey–West, S = 1.3√T, fixed-b critical values); NAICS 54 excluding
   5415 shown as comparison. The NAICS 2017 → 2022 change for software publishers and 518 needs a
   bridge (ES: no splice without one) [Q12]. Δ = 5% of employment, 3% of wages.
6. **S6, data scientists and research scientists** (15-2051, 15-1221): the H3 and H4 estimates for
   each, separately, as the author decided.
7. **S7, who works there (ACS PUMS 2019 and 2024):** for the software group and for top-tercile
   exposure occupations, employment by age (22–29, 30–44, 45–64), education, sex, race and
   Hispanic origin, and census division, with SDR replicate-weight intervals (80 replicates); the
   change 2019 → 2024 in each share. Descriptive; used for "who loses" (section 11).
8. **Heterogeneity (H1):** by occupation wage tercile (OEWS May 2021) and by majority-degree
   occupations; BH family.
9. **ν for the flagship [Q11]:** new titles per 1,000 write-ins per year, by exposure tercile and
   window, with intervals.
10. **Exploratory only:** the augmentation/automation split (Q11); embedding-based novelty;
    the H4 equation for 15-1251 programmers, 15-1252 developers and 15-1253 QA separately over May
    2021–May 2025, where all three are on 2018 SOC, with H4 itself kept on the pooled group
    (author decision 2026-10-28, prior-art audit); anything not listed here. Indeed postings indices are shown as descriptive context only (Q7).

## 11. Economic magnitudes and who loses

Every confirmatory and secondary estimate is restated in jobs, wages and dollars, at May 2025 OEWS
levels (May 2021 levels shown in this draft), with intervals carried through. The translations are
fixed now:

- **H1 → jobs in new work.** The share of an occupation's write-ins that are new titles, times its
  OEWS employment, is read as employment in new titles (assumes the write-in sample represents
  the occupation's workers [layout; Q3]). The counterfactual removes the 2024 exposure tilt:
  J<sub>1</sub> = Σ<sub>o</sub> emp<sub>o</sub> · s<sub>o,2024</sub> · (1 − exp(−β<sub>1</sub>E<sub>o</sub>)),
  reported by exposure tercile; times the occupation's mean wage gives a wage bill (assumes new
  titles pay the occupation mean; stated).
- **H2 → shelter.** θ divided by the cross-occupation sd of exposure (0.21) gives the move in the
  exposure distribution: θ = −0.10 is new work about as exposed as an occupation at the 31st
  percentile instead of the median. The wage bill of new-title employment (from J<sub>1</sub>) is
  split into above- and below-median exposure.
- **H3 → software new-title jobs:** software employment × new-title share × (exp(β<sub>3</sub>) − 1).
- **H4 → jobs and dollars:** jobs = May 2019 group employment × (exp(β<sub>4</sub><sup>emp</sup>) − 1);
  wage bill = jobs × mean wage + employment × mean wage × (exp(β<sub>4</sub><sup>wage</sup>) − 1).
  At May 2021 levels Δ<sub>4a</sub> = 0.05 is about 85,000 jobs and $9.9 billion a year;
  Δ<sub>4b</sub> = 0.03 is about $6.0 billion a year.
- **Who loses (and who gains).** For each negative estimate, the workers in the occupations it
  concerns are described from S7: how many, their age (juniors 22–29 named separately, linking to
  Paper 4), education, sex, race and region. For positive estimates, the same for gainers. This is
  composition, not a causal effect by group, and is labelled so. Where the program's race metric
  applies (HANDOFF decision 2), losses are also stated in worker units at pre-shock (May 2021) wages.

## 12. Precision: margins, MDE and power

Margins are fixed above and do not change. MDEs (80% power, 5% two-sided) are computed in the dry
run from the real layout with simulated outcomes; the numbers below are **rough, provisional,
from assumptions stated here, not from data**, and are replaced at the dry run.

| | Δ | Provisional MDE | Assumptions |
|---|---|---|---|
| H1 | 0.223 | about 0.15 if each sample has about 2,000 new titles; about 0.31 if 500 | Poisson variance with overdispersion 3; var(E) = 1; SE ≈ √(φ (1/K<sub>19</sub> + 1/K<sub>24</sub>)) |
| H2 | 0.10 | about 0.07 with 300 new tasks; about 0.15 with 100 | Within-occupation sd 0.30 (Eloundou human labels, section 0.2); two comparators per new task; design effect 1.5 |
| H3 (secondary) | 0.223 | about 1.1 (a threefold change) | About 40 new software titles per sample; a single group |
| H4a (secondary) | 0.05 | about 0.3–0.6 | Placebo-group residual sd 0.10–0.20 (a guess; the dry run replaces it with the sd of the 2013→2019 residuals, read as a single number, Q6) |
| H4b (secondary) | 0.03 | about 0.15–0.3 | Same, wages less dispersed (guess) |

**Dry run on the stand-in layout (2026-10-31 and the re-check of 2026-11-02, dryrun/RECHECK.md).**
H3 with count-matched placebo sets: MDE about 3.8Δ (large layout, φ = 1) to 7.7Δ (φ = 3), above 8Δ
in the small layout; H3 is descriptive (D-2.5). H4 with size-matched triples, truth
β<sub>4</sub> + J<sub>g</sub>: MDE about 5.4Δ and 10.9Δ (H4a, residual sd 0.10 and 0.20) and 4.7Δ
and 9.2Δ (H4b, sd 0.05 and 0.10). The provisional numbers in the table stay as the record; the
real-layout dry run replaces them.

**Real layout, provisional (2026-11-05; dryrun/precision_real_layout.json; not the dry run of
section 13).** H1's binomial-form PPML on the real units (511 with exposure), write-in counts
(about 10,400 per sample) and exposure, with simulated counts at the stand-in totals and no planted
effect, 200 draws per cell: median se 0.033 (2,000 new titles a sample, φ 1), 0.056 (2,000, φ 3),
0.067 (500, φ 1), 0.116 (500, φ 3); MDE 0.09, 0.16, 0.19 and 0.32 (0.41, 0.70, 0.84 and 1.46 Δ). The
software group has 124 (2019) and 144 (2024) write-ins. The numbers of record come from the full
real-layout dry run, which the author schedules; the totals of new titles stay assumptions until
the run.

**Numbers of record: real-layout dry run (2026-11-05; dryrun/real_layout/summary.json; check 1
of section 13, 36 H1/H3 scenarios × 2,000 replications on the real units, write-in counts,
exposure and 2009 crosswalk, simulated counts; author go-ahead 2026-11-05).** The totals of new
titles stay the stand-in assumptions (about 2,000 or 500 a sample). H1 MDE at 80% power (mean CR1
se at β<sub>1</sub> = 0): **0.097 (0.43 Δ)** large, φ 1; **0.164 (0.74 Δ)** large, φ 3; **0.194
(0.87 Δ)** small, φ 1; **0.332 (1.49 Δ)** small, φ 3. Permutation-test power at ±Δ: 1.00, 0.97,
0.90–0.92 and 0.51. **Check 1 against its criteria:** 95% coverage of the CR1 interval in 93–97% in
31 of 36 cells (0.906–0.925 in the others: ±2Δ in the large layout and β<sub>3</sub> = +1); bias
within 2 Monte Carlo se in 12 of 36 (largest |bias| 0.025 at ±2Δ and 0.03–0.04 under a planted
β<sub>3</sub> = ±1, the disclosed leakage of D-2.9); **size of the permutation test of record at
β<sub>1</sub> = 0: 6.95–10.7% over the 20 null cells, so it FAILS the 4–6% band** (CR1 t-test
5.2–9.4%); on the stand-in layout it was conservative (2.5–3.8%). H3 (descriptive), count-matched
randomisation: size 0.5–4.7%, 95% coverage 0.92–1.00. The provisional numbers above are kept as the
record of what was assumed. H2, H4 and S5 have no real-layout run yet (H2 needs the post-window
statement count, an outcome; H4 needs OEWS); their stand-in numbers stand.

**Numbers of record for H1 under the studentised permutation test (2026-11-06;
dryrun/power_record.json; `ailabor.analysis.p2_power_record`).** The p-value of record changed on
2026-11-05 (section 7), so H1's MDE and power were recomputed for it, as the author asked, before
any real outcome. Simulated counts on the real layout (as check 1), β<sub>3</sub> = 0, 999
permutations per replication; β<sub>1</sub> on a grid of 1.00–1.20 × the CR1 MDE above (2,000
replications per point) and at ±Δ (1,000 each). MDE = the β<sub>1</sub> where the rejection rate
reaches 0.80, by linear interpolation on the grid (a probit fit over the grid agrees within
0.001):

| Cell | MDE (× Δ) | CR1 MDE above | Power at +Δ / −Δ |
|---|---|---|---|
| large, φ 1 | **0.101 (0.45 Δ)** | 0.097 | 1.00 / 1.00 |
| large, φ 3 | **0.176 (0.79 Δ)** | 0.164 | 0.95 / 0.93 |
| small, φ 1 | **0.204 (0.91 Δ)** | 0.194 | 0.86 / 0.85 |
| small, φ 3 | **0.346 (1.55 Δ)** | 0.332 | 0.41 / 0.41 |

The MDEs are 1.04–1.07 × the CR1 ones (the diagnosis expected about 1.08–1.10). Monte Carlo se of
a power near 0.80 is 0.009 at 2,000 replications and 0.013 at 1,000. The test's size on the real
layout is the diagnosis's: 3.8–5.9% over the 16 null cells without leakage, 15 of 16 in the 4–6%
band (the miss, 3.8%, is on the conservative side), and its inverted interval covers in 16 of 16
cells (0.935–0.958). These replace the permutation-test power above as the numbers of record;
the CR1 MDE stays as the CR1 interval's.

**Stated in advance.** H1 and H2 can reach their margins only if the samples are near the larger
assumptions; H3 and H4 almost certainly cannot, and "inconclusive" is their expected label under
an effect of size Δ. Their estimates and intervals are still the result. For that reason the
author made them secondary (Q1, 2026-10-28).

## 13. Dry run, simulation checks and tests (before the freeze)

All on simulated outcomes or synthetic text; no outcome computed from real data. Pass criteria
fixed now.

1. **H1/H3 PPML.** Counts simulated (negative binomial, φ ∈ {1, 3}) on the real occupation list
   and the real n<sub>o,t</sub>, with β<sub>1</sub> ∈ {0, ±Δ, ±2Δ} and β<sub>3</sub> ∈ {0, ±Δ,
   ±1}; 2,000 replications (raised from 500 so that the 4–6% size band is about ±2 Monte Carlo
   standard errors; author decision 2026-10-29 on PR #90). Pass: bias within simulation error; 95% interval coverage 93–97%;
   randomisation test size 4–6% at β = 0. MDE and power at Δ recorded (section 12).
2. **H3/H4 randomisation inference.** Size 4–6% under no effect; power curve over β.
3. **H2.** Ratings simulated with occupation clustering, rater noise (κ 0.4–0.8) and known θ ∈ {0,
   ±0.05, ±0.10, ±0.20}; coverage 93–97%; MDE recorded.
4. **H4.** Simulated long differences with known β<sub>4</sub> and realistic dispersion; the
   aggregated-unit code reproduces hand-computed group sums exactly.
5. **S5 pretest.** Simulated trend-stationary and unit-root series with a planted 2023 break;
   both branches computed; the "does it matter" classification matches the planted truth.
6. **Text code.** The normaliser and matcher on synthetic titles with known matches (exact and
   fuzzy), the task-diff rule on synthetic releases and the AI-mention flag of 4.2 on synthetic
   statements (including "prompt" in its "timely" sense): exact recovery.
7. **Rater.** The determinism rerun of 4.4 (200 seeded items; with the fixed sampling settings
   outputs need not be identical, and the share of items with the same modal label is reported
   from the saved item-level labels) and the validation of 4.4 on the held-out occupations. The
   missing-label rule is tested on simulated wordings with known missingness
   (tests/estimators/test_p2_secondary.py), and the level calibration of 4.4 on simulated
   validation and H2 data with a known map before the tag (tests/estimators/test_p2_calibration.py).
8. **Shape check.** The full pipeline once on synthetic values with the real files' shapes, codes
   and missingness.

**Tests to build** (CLAUDE.md): tests/estimators/test_p2_ppml_gradient.py (known β<sub>1</sub>,
β<sub>3</sub>), test_p2_randinf.py (size and inversion), test_p2_within_gap.py (θ with CR3),
test_p2_trend_extrap.py (S5 branches and HAC); tests/unit/test_p2_titles.py (normaliser, matcher,
task diff). Cross-checks: tests/crosscheck/test_p2_fixest.py (pyfixest `fepois` vs R
`fixest::fepois`; `feols` CRV3 vs clubSandwich CR2/CR3). **No code is written in this PR.**

**Run time (estimate before running, as the program requires).** The regressions and
randomisation runs are seconds to minutes on one core. The rater dominates: about (N<sub>new</sub>
× 3 + validation set + 150) items × 3 prompts × 2 models; with N<sub>new</sub> = 300 and a
validation set of 2,000 tasks, about 17,000 calls. The dry run measures seconds per call and
records the total. Rating runs on the shared Spark GPU only after the author confirms it is free
(Q8).

## 14. Figures (presentation only; docs/figure_style.md)

Python writes tidy files; R draws with `R/figures/theme_ailabor.R`; light and dark PNGs and PDFs.

1. **New-title rate by exposure** (binned, 20 bins) for 2009, 2019 and 2024, with PPML fits and
   50/90/95% bands.
2. **Exposure of new vs existing tasks:** quantile dotplots by window, with [−Δ, Δ] shaded on the
   difference.
3. **All H estimates** (coefficient plot): H1 and H2 in a panel headed confirmatory, H3 and H4 in a
   panel headed secondary with the no-power statement in the caption; estimate, nested 90/95%
   intervals, ±Δ shaded, label as a text column.
4. **Software group:** H3 and H4 estimates against the placebo distribution (histogram of placebo
   β with the software value marked). The H4a panel also shows, as a descriptive line only, the path
   implied by the BLS 2023–33 projection for software developers (Machovec, Rieley and Rolen 2025,
   *Monthly Labor Review*: 1,692.1 to 1,995.7 thousand, about 0.0165 log points a year); it is a
   projection, not a counterfactual, and Δ<sub>4a</sub> stays 0.05 (author decision 2026-10-28, prior-art audit).
5. **Software industries (S5):** quarterly log employment with the pre-2020 extrapolation and its
   bands, both pretest branches, NBER recessions shaded.
6. **Who loses or gains:** jobs and wage bill by group (S7), with intervals.
7. **Exposure-measure comparison:** H1 and H2 under every measure of section 5.

## 15. Revisit plan (RP; R1 Bonferroni over planned looks)

Each update tests the new data alone with the frozen rules (R1); the pooled estimate is
descriptive; a conclusion changes only if both agree.

| Hypothesis | Trigger (inferred dates) | What is new | Planned looks L | α per look |
|---|---|---|---|---|
| H2, S1 | O\*NET 32.0 (about 2027-08) and 33.0 (about 2028-08) | Tasks from updates dated after the 31.0 cut-off only | 2 | 0.025 |
| H4a, H4b (secondary) | OEWS May 2028 (about 2029-04): pools November 2025 to May 2028, the first window that does not overlap May 2025 | A non-overlapping post window | 1 | 0.05 |
| H1, H3 (H3 secondary) | A new Census public-use write-in sample, if one is published before 2030-12-31 (none is scheduled) | A new independent sample against the index edition before it | 1 | 0.05 |
| S5, S7 | QCEW each year; ACS 1-year 2025 (about 2026-12 to 2027-01) and 2026 (about 2027-09) | Quarters; a year of PUMS | descriptive, no label | — |

OEWS May 2026 and May 2027 overlap the May 2025 window and are not looks. **Expected tightening**,
as formulas now and numbers at the dry run: for H2 the SE scales with
1/√(N<sub>new</sub><sup>update</sup>), so a look adds power only if a release adds at least about
as many new tasks as the first analysis had; for H4 a new window is an independent replication
with the same MDE, so it can confirm a large effect but not firm up a small one. Further looks
are exploratory.

**R4 (docs/revisit_policy.md): resolved** (author decision 2026-10-28, Q2): the Census public-use
write-in samples replace the restricted full text; the full text is out of scope.

## 16. Prior art and where we expect to agree or differ

All references below were checked on 2026-10-28 against a primary or registry page (publisher or
Crossref DOI record, NBER, arXiv, SSRN, Harvard Dataverse or the authors' site). Where a working
paper has several versions, the version read is named. Nothing here is cited from memory.

**What we take.**
- *Task framework.* Acemoglu and Restrepo (2018), "The Race between Man and Machine", *AER*
  108(6): 1488–1542 (doi 10.1257/aer.20160696), and (2019), "Automation and New Tasks", *JEP* 33(2):
  3–30 (doi 10.1257/jep.33.2.3): displacement versus reinstatement through new tasks; the reason
  H1 and H2 are the two questions.
- *Measuring new work by new titles.* Lin (2011), "Technological Adaptation, Cities, and New
  Work", *REStat* 93(2): 554–574 (doi 10.1162/REST_a_00079), and Autor, Chin, Salomons and
  Seegmiller (2024), "New Frontiers: The Origins and Content of New Work, 1940–2018", *QJE* 139(3):
  1399–1465 (doi 10.1093/qje/qjae008): new titles found by comparing successive editions of the
  Census index and its write-ins. We take the method (titles absent from an earlier index edition)
  and apply it to 2019 and 2024. Their replication record (Harvard Dataverse doi
  10.7910/DVN/7RYD2E, CC0 for the record) points to files on Harvard SharePoint that were not opened;
  whether their title lists are there, and under what licence, is unchecked.
- *Exposure.* Eloundou, Manning, Mishkin and Rock (2024), "GPTs are GPTs", *Science* 384(6702):
  1306–1308 (doi 10.1126/science.adj0998; rubric in arXiv 2303.10130); Felten, Raj and Seamans
  (2021), *SMJ* 42(12): 2195–2217 (doi 10.1002/smj.3286); Webb (2020), "The Impact of Artificial
  Intelligence on the Labor Market", SSRN 3482150 (working paper).
- *Methods.* Callaway, Goodman-Bacon and Sant'Anna (2024), "Difference-in-differences with a
  Continuous Treatment", NBER w32117 (working paper; no journal yet); Rambachan and Roth (2023),
  *REStud* 90(5): 2555–2591 (doi 10.1093/restud/rdad018).

**Closest work, and where we expect to agree or differ** (expectations written now, before any
data; the comparison table is filled after the run whatever it shows).

| Paper | What it does | Our expectation, and why |
|---|---|---|
| Autor, Chin, Salomons and Seegmiller (2024) | New titles 1940–2018; augmentation innovations create new work, automation innovations erode it | *Not directly comparable* (different period, treatment from patents not LLM exposure). If generative AI acts mainly as augmentation in exposed occupations, H1 > 0 would agree with them; H1 ≤ 0 would differ, and we say which |
| Marguerit (2025), "Augmenting or Automating Labor? The Effect of AI Development on New Work, Employment, and Wages", arXiv 2503.19159 | US 2015–2022, new job titles; augmentation AI raises new work in high-skill occupations, automation AI lowers it in low-skill ones; IV from AI development abroad | Closest on new titles and AI, but pre-ChatGPT and with an augmentation/automation split we lack (Q11). Agree if H1's heterogeneity (S8) shows more new titles in high-wage exposed occupations; we cannot test his low-skill automation channel |
| Harris (2026), "The New Work of Generative AI", SSRN 7608062 (doi 10.2139/ssrn.7608062; read via its Crossref record, the deposit of 2026-10-22, which is the version cited; an earlier SSRN wording is unverified) | 18.6 million duty statements in US postings, 2019–2026; a duty is new if nothing in early-2019 postings is close; in the most AI-using third of occupations new duties rose from about 1 in 100 lines (2022) to nearly 5 (2026); four-fifths are about AI itself; half have no related O\*NET task | The nearest prior result for H1, from postings rather than worker reports. We expect to *agree in sign* for H1 if worker-reported titles follow postings, but our counts are of titles held, not duties advertised, and lag postings. Because four-fifths of his new duties are about AI itself, statements naming AI may be a large share of our new tasks, and a rater may score them as exposed because they name the technology, pushing θ toward 0 or above. θ without AI-mention statements is primary, as approved, and θ on all new statements is the secondary estimate of 4.2 (author decision 2026-10-28, follow-up decisions on PR #77). *Agree* if θ < 0 holds after that exclusion |
| Humlum and Vestergaard, NBER w33777 (revised March 2026 as "Still Waters, Rapid Currents: Early Labor Market Transformation under Generative AI"; earlier "Large Language Models, Small Labor Market Effects", BFI WP 2025-56) | Danish surveys linked to registers; the May 2025 version reports new job tasks for 8.4% of workers; the 2026 version reports 12% of users with new workloads (about 8 pp entirely new tasks) and roughly 18% of users performing new tasks where employers run chatbot initiatives (wording corrected (author decision 2026-10-28, prior-art audit)), 53–91% of new tasks tied to AI use, AI integration most common in IT support and software development | Survey shares of workers, not titles or task statements; *not comparable* in level. Their concentration of new AI-integration work in software leads us to expect H3 ≥ 0 if anything; a negative H3 would differ |
| Acemoglu, Autor, Hazell and Restrepo (2022), *JOLE* 40(S1): S293–S340 (doi 10.1086/718327) | AI-exposed establishments post AI vacancies and cut non-AI hiring; no detectable occupation-level effect, 2010–2018 | Pre-generative; agree if our occupation-level estimates (H1, H4) are small relative to Δ |
| Atalay, Phongthiengtham, Sotelo and Tannenbaum (2020), *AEJ: Applied* 12(2): 1–34 (doi 10.1257/app.20190070) | Task change in newspaper ads 1950–2000, much of it within titles | A caution for H1: new work can arrive inside existing titles, which title counts miss; S1 (tasks) is our partial answer |
| Brynjolfsson, Chandar and Chen, "Canaries in the Coal Mine?" (Stanford Digital Economy Lab; August 2026 version read) | ADP payroll: workers 22–25 in AI-exposed occupations 19% below the path of less-exposed peers (earlier versions 13%, 16%); holds outside tech; its CPS appendix has only 23–48 young developers a month | H4 is not age-specific and uses OEWS; S7 shows the junior share. We expect H4a ≤ 0 if their pattern extends to the whole software group, but their effect is concentrated in the young, so H4a may be small; *agree* means the S7 junior share falls |
| Hosseini Maasoum and Lichtinger (2025, rev. 2026), "Generative AI as Seniority-Biased Technological Change", SSRN 5425555 | Résumés and postings; junior employment falls at adopting firms from 2023Q1 | As for Canaries: relevant to who loses (S7), not to new titles; uses "GenAI integrator" postings as an adoption marker |
| Gimbel, Kinder, Kendall and Lee (2025), Yale Budget Lab, "Evaluating the Impact of AI on the Labor Market: Current State of Affairs" | CPS: occupational mix changing only slightly faster than in past shifts; exposure unrelated to employment changes (report page dated 1 October 2025, no later revision shown; a separate tracker page is updated; author decision 2026-10-28, follow-up search) | Expect *agreement* with a small H4 gradient (b in 6.4); differ if b is beyond ±Δ |
| Dominski and Lee (2025), arXiv 2507.08244 | CPS 2022–23 vs 2024–25: higher LLM-rated exposure goes with lower employment and hours, more for the young | The opposite expectation for b in 6.4 from Gimbel et al.; our result will sit with one or neither, and we say which |
| Cui, Demirer, Jaffe, Musolff, Peng and Salz (2026), *Management Science* (doi 10.1287/mnsc.2025.00535); Peng, Kalliamvakou, Cihon and Demirer (2023), arXiv 2302.06590 | Copilot raised completed tasks by about 26% in field experiments (larger for less experienced developers) and task speed by 56% in a lab task | Productivity, not employment; with Bessen (2019, *Economic Policy* 34(100): 589–626, doi 10.1093/epolic/eiaa001), elastic demand would let such gains raise software employment (H4a > 0) and inelastic demand would cut it; H4 cannot separate the two (Paper 5's job) |
| Wang, Wei and Wang (2026), arXiv 2605.23159 | Exposure of tasks in postings over time; reallocation across jobs explains about 52% of the aggregate fall in exposure and redesign within jobs about 39.5% (v1, 22 May 2026; numbers added (author decision 2026-10-28, prior-art audit)); senior jobs adjust mainly by reallocation, junior jobs by both | Related to H2's question at the posting level; not comparable in unit |

**Added by the prior-art audit** (author decision 2026-10-28, prior-art audit) (docs/research_notes/prior_art_audit_p2_p4_p6.md;
each checked on 2026-10-28 at an NBER, arXiv, SSRN/Crossref, agency or publisher record):

| Paper | What it does | Our expectation, and why |
|---|---|---|
| Autor, Chin, Salomons and Seegmiller (2026), "What Makes New Work Different from More Work?", NBER w34986 | Confidential ACS write-ins 2011–2023 linked to index titles within 3-digit occupation; 18.3% of workers in titles introduced since 1970; new-work premium about 2.7 log points within occupation; GPT-4o labels 55% of 28,007 new titles technology-linked; "we do not capture new titles introduced between 2019 and 2023" | The method's own update, and the window Paper 2 fills. Our primary rule (no match in R(t)) differs from theirs (a match to an index-added title); robustness 13–14 use theirs. *Agree* if new titles concentrate in professional and managerial occupations, as in their 2011–2023 data |
| Bessen (2026), "Why AI hasn't killed software developer jobs", BU TPRI report (31 March 2026) | Developers a record 2.5 million (February 2026), up more than 400,000 since ChatGPT; output per developer +6.0% a year 2022–25 against 3.9% in 2003–22; called preliminary; the developer series is monthly, January 2018 to early 2026, and the report names no data source (author decision 2026-10-28, follow-up search) | The nearest prior result for H4a. *Agree* if β<sub>4</sub><sup>emp</sup> ≥ 0; *differ* if below −Δ. Different series and counterfactual (ours nets out exposure and the pre-2019 trend) |
| Crane and Soto (2026), "AI and Coder Employment: Compiling the Evidence", Finance and Economics Discussion Series 2026-018, Federal Reserve Board (doi 10.17016/feds.2026.018; a FEDS working paper, not a FEDS Note, issued March 2026, Crossref record 2026-04-08; abstract read) (author decision 2026-10-28, follow-up search) | O\*NET linked to the CPS: employment of coders (programming-intensive occupations) "has decelerated sharply since the introduction of ChatGPT", not "attributable to the exposure of coders to slowing industries", so "an occupation-specific shock"; coder employment "has continued to grow … though much more slowly than it did pre-2022" | The counterpart to Bessen for H4a. *Agree* if β<sub>4</sub><sup>emp</sup> is negative but within −Δ (a slowdown, not a collapse); *differ* if it is ≥ 0, as Bessen's series suggests; below −Δ would be a larger fall than theirs, and we say so. Their coder group and CPS counts differ from our three-occupation OEWS group |
| Bhatta (2026), "Is There a Junior Penalty? Generative AI and Early-Career Software Developers in U.S. Public Data", SSRN 7469778 | Software-development postings −54% after ChatGPT, 58% of the fall from the 2022 peak earlier; developer employment kept growing; no shift in the occupation's CPS age composition; wage distribution compressed | *Agree* if H4a ≥ 0 and the S7 junior share is flat; *differ* if H4a < −Δ or the junior share falls |
| Liongosari, Kavanagh-Smith, Kantenga and Carpanelli (2026), "U.S. Software Engineer Talent Landscape", LinkedIn Economic Graph (February 2026) | AI Engineers' share of hires 14 times its 2019 level; transitions into generative-AI engineering under 1% of software job switches but nearly ninefold since 2021 | AI titles forming inside software; *agree* if S2's AI-keyword share of software write-ins rises 2019 → 2024. Hires by title, not titles held |
| Gan (2026), "Execution and Evaluation", arXiv 2607.20807 (v2, 23 Oct 2026); Mouchel, Bouquet and Sheffi (2026), arXiv 2605.15474; Yin and Ogut (2026), arXiv 2605.21743 | LLM scoring of all O\*NET tasks, 0.81 correlation with four blinded human coders (Gan); grounded labelling preferred over zero-shot in over 72% of disagreements (Mouchel et al.); platform choice moves post-ChatGPT employment coefficients by a factor of 1.9 (Yin and Ogut) | Rater validity (4.4): our κ against Eloundou human labels is reported beside Gan's 0.81; Mouchel et al. are a stated limitation of zero-shot rating; Yin and Ogut support a pre-2023 treatment (section 5) |
| Massenkoff and McCrory (2026), Anthropic; Tomlinson, Jaffe, Wang, Counts and Suri, "Working with AI: Measuring the Applicability of Generative AI to Occupations", arXiv 2507.07935 (v7, 23 Oct 2026) | Usage-based exposure: computer programmers the highest observed coverage (75%); Copilot applicability rising over the sample | Post-2022 usage measures; context only, not treatments. The gap between programmers and developers is why exploratory item 10 splits the group |
| Machovec, Rieley and Rolen (2025), "Incorporating AI impacts in BLS employment projections", *Monthly Labor Review*, February 2025 | Software developers 1,692.1 thousand (2023) to 1,995.7 thousand (2033), +17.9% | A projection, shown as a descriptive line in figure 4; not a margin |
| Kennedy (2026), Indeed Hiring Lab, 17 Sep 2026; Azar, Gine and Sanz-Espín (2026), "The College Wage Premium in the Generative AI Era", SSRN 7364838 | Posted pay rose more in the most-exposed tercile (post-ChatGPT premium 2.4–5.7% by specification) and the entry-level share of its postings fell from 29% to 10%; CPS ORG wages grew more slowly in exposed occupations (−0.086 from zero to full exposure by 2026) | Opposite signs for H4b's exposure gradient b; we say which, if either, our estimate sits with. Composition (fewer junior postings) can raise mean wages without raises |
| Ozkan and Sullivan (2025), St. Louis Fed *On the Economy*, 26 Aug 2025; Eckhardt and Goldschlag (2025), "AI and Jobs: The Final Word (Until the Next One)", EIG (now verified); Demirci, Hannane and Zhu (2025), *Management Science* 71(10) | Unemployment change 2022–25 correlates 0.47 with Eloundou exposure; unemployment rose 0.30 pp in the most exposed quintile vs 0.94 pp in the least; automation-prone freelance coding and writing posts −21% within eight months | Conflicting context for H4's gradient b; not age- or title-specific |
| Kogan, Papanikolaou, Schmidt and Seegmiller, NBER w31846 (rev. Nov 2025; now verified); Hampole, Papanikolaou, Schmidt and Seegmiller, NBER w33509; Acemoglu, Kong and Restrepo, NBER w32872 | Labour-saving technology lowers incumbents' earnings, augmenting technology raises affected groups' wage bills mainly through employment; task-concentrated AI exposure lets workers shift effort; the handbook task model with new tasks | Framework and mechanism for H2 (reallocation toward less-exposed tasks, θ < 0) |
| Kim, Merritt and Peri (2024), NBER w32526; Deming and Noray (2020), *QJE* 135(4); Kalyani et al. (2025), *QJE* 140(2) | An embedding measure of new work (local college share predicts it); fast skill obsolescence in STEM; new-technology jobs start few and high-skill | Alternative novelty measure (exploratory item 10); a reason software's pre-AI churn must be the baseline for H3; a reason H1 may be inconclusive in a two-year post window |
| O\*NET Center (2025), "Identification of Emerging Tasks in the O\*NET System: A Revised Approach"; Lewis, Gregory and Morris (2025), "Adding Drone-Specific Tasks to the O\*NET Database … using ChatGPT"; SOC Policy Committee, 2028 SOC revision notice (12 June 2024) | How new task statements arise (incumbent and expert write-ins, NLP-assisted review); ChatGPT-proposed, expert-validated tasks for 55 occupations; the 2028 SOC notice does not mention AI occupations | Documentation for 4.2 and the exclusion of LLM-drafted statements; official classification does not yet name AI work, which new titles can show first |

**Added by the follow-up search** (author decision 2026-10-28, follow-up search)
(docs/research_notes/prior_art_followup_search.md §4 and §9.2; each checked on 2026-10-28 at an
arXiv, Crossref, publisher, agency or O\*NET record):

| Paper | What it does | Our expectation, and why |
|---|---|---|
| Chen, Fang, Wang and Yang (2026), "The Pulse Beneath the Job Title: Monthly Readings of Requirements and Tasks from 750 Million Chinese Job Ads", arXiv 2608.26924 (v1, 27 Aug 2026; relevant sections read) | 752.6 million Chinese postings, 2022–2026; 44,479 tasks scored 0–1 for LLM exposure by LLM raters. Appendix A (exploratory): the 100 fastest-emerging task bundles are "less LLM-exposed (−0.11)" than the 500 highest-volume incumbent bundles, "descriptive screening devices, not evidence of job redesign". Main text: mention-weighted exposure falls about 0.012 from 2023Q4 to April 2026, "chiefly a re-weighting across occupations rather than a rewriting of any occupation's own task mix" | The nearest result for H2. *Agrees in direction* if θ < 0; *differs* in construct and design (posting bundles, not O\*NET statements; between-set, not within occupation; China; exploratory). θ is reported beside their −0.11. If θ ≈ 0 (inside ±0.10), the comparison is their flat within-occupation task mix, stated in 6.2 |
| Suh and Park (2026), "AI and the Emergence of New Tasks", SSRN 7158038 (abstract) | Korean AI-software subsidy, staggered event study: adoption reallocates workers "to new tasks while reducing them in pre-existing tasks", driven by "rising demand for AI-related computer and managerial tasks"; no magnitudes in the abstract | Cite only. Same composition point as Harris (new tasks are AI-related); no exposure rating |
| Teutloff, Einsiedler, Kässi, Braesemann, Mishkin and del Rio-Chanona (2025), "Winners and losers of generative AI: Early Evidence of Shifts in Freelancer Demand", *JEBO* 235: 106845 (doi 10.1016/j.jebo.2024.106845; abstract and front matter) | Freelance postings; GPT-4o classifies skill clusters; substitutable skills "by 20–50% relative to the counterfactual trend" lower; machine-learning programming +24%; "AI-powered chatbot development nearly tripled" | Cite only. New AI-building work grew fastest (Harris's point again); a precedent for LLM classification (4.4) |
| Vestrelli and Fronzetti Colladon (2026), "Occupational Uniqueness and Wage Growth", arXiv 2610.28133 (v1, 20 Oct 2026; abstract) | 196,563 DOT and O\*NET task statements, 1977–2018: adding highly diffused tasks goes with lower wage growth; economy-wide task addition with higher wage growth | Cite only. A pre-AI method for tracking task additions across releases; ends in 2018, before H2's window |
| Putka, Voss and Lewis (2026), "Indexing the Impact of AI within the O\*NET System: A Review of Methods and Development of Recommendations", O\*NET Resource Center, June 2026 (report read) | Reviews 19 AI-impact studies; task-only measures may overstate AI's effect; recommends O\*NET consider "a suite of potentially 16 AI impact indices", LLM-built and regularly updated; does not address new tasks | Cite only. An official critique of task-only exposure (sections 4.4, 5). If O\*NET publishes such indices before the layout check, they are noted as a possible rater benchmark; the pinned rater does not change |
| Espinal Maya and Jiménez Londoño (2026), "The Delegation Divide…", arXiv 2610.30752 (v1, 22 Oct 2026; abstract) | Two LLMs rate all 18,796 O\*NET 30.2 task statements on a preregistered rubric; κ 0.77 between models, 0.85 between a blind human rating of 300 tasks and the model consensus; r 0.93 with Eloundou at occupation level | Cite only. A rater benchmark for 4.4: our κ against Eloundou human labels is reported beside theirs and Gan's 0.81 |
| Adrjan (2026), "AI Is No Longer Just a Tech Occupation Story: It's Spreading Across Job Titles in the US and Europe", Indeed Hiring Lab, 8 July 2026 (post read) | "AI-touched" US titles 264 (2.6%) in 2022 and 822 (8.3%) in Q1 2026; 63% outside tech | Cite only. The primary source for the "tripled" figure the notes cite via HR Dive (section 0.2); context for S2: expect AI-keyword write-ins outside software too |
| Martin-Caughey (2023), "Category Cohesion: Using a Similarity Index to Understand the Measurement and Meaning of Occupations", Census SEHSD-WP2023-28 (abstract); his *ASR* 86(5): 960–999 (2021) uses GSS text, not the ACS | ACS write-ins 2011–2021: "little change in similarity over the period studied"; "similarity is highly sensitive to changes in the survey questionnaire" | Cite as a threat to H1 (4.1): a questionnaire change between samples can move the new-title rate |
| O\*NET data dictionaries, releases 29.0–31.0 (Task Statements, Emerging Tasks) | Domain Source "AI/SME" in Emerging Tasks from 29.3 (May 2025); "Analyst" inside the rated Task Statements from 30.1 (December 2025); 31.0 released August 2026 | Documentation for 4.2's named Domain Source sample and the 2019–2026 layout table |

*Agree*: their estimate (or sign, where their measure differs) lies inside our 90% interval;
*differ*: outside; *not comparable*: measure, unit or period differs, with the reason.

**Not verified, not cited:** a St. Louis Fed note on young-worker unemployment (Rodgers and Kassens,
St. Louis Fed *On the Economy*, 22 June 2026, may be it; not confirmed). The "April 2026 Federal
Reserve note on programming jobs" listed here before is Crane and Soto, FEDS 2026-018 (coder
employment, CPS; a FEDS working paper issued March 2026, Crossref record 2026-04-08), now verified
and cited in the H4 rows (author decision 2026-10-28, follow-up search).

**Novelty** (author decision 2026-10-28, follow-up search). No paper we found scores new O\*NET
task statements or new titles for AI exposure within occupation. Chen et al. (2026) find emerging
task bundles in Chinese postings less LLM-exposed than incumbent bundles (exploratory,
between-set); Autor, Chin, Salomons and Seegmiller (2026) and Harris (2026) classify new titles or duties as technology- or
AI-related. H2 stays confirmatory and new; Harris is the nearest on new work and Chen et al. the
nearest on its exposure, and both must be engaged (earlier wording (author decision 2026-10-28,
prior-art audit)). The search could not reach OpenAlex, Semantic Scholar, Google Scholar or SSRN
full texts, so "found" is bounded by those gaps (follow-up search §11).

## 17. Reporting

- Every estimate listed here goes to papers/p2_new_work/analysis/findings.yaml, whatever its sign
  or label, with estimate, SEs, 90% and 95% intervals, raw and adjusted p, Δ, MDE, N and clusters.
- Results lead with sizes in economic units (section 11); the label is a column.
- One interpretation section, written after all results are in, covers every result with its label
  beside it (ES rule 8.4).
- Findings that AI exposure creates new work, destroys it or does neither, and that new work is
  more, less or equally exposed, get equal prominence.
- Exploratory analyses in their own section, never relabelled.
- A METHODS.md mapped to code and tests, as for every paper.

## 18. Out of scope

The automation hazard of new work over time (flagship, from Paper 1); the restricted full ACS
write-in text; title-level postings (Q7); causal effects on displaced workers (Paper 3); junior
hiring as such (Paper 4); demand elasticities (Paper 5); legal mandates (Paper 6).

## Appendix A. Author items (Q1–Q15), all decided 2026-10-28

| # | Item | Decision | Proposal in the draft | Alternatives | Why it matters |
|---|---|---|---|---|---|
| Q1 | Scope of the software part | **Decided 2026-10-28: alternative (a), not the proposal.** H3, H4a, H4b are secondary: reported in full, with the no-power statement first (section 2), outside the Holm family; the confirmatory family is H1 and H2 (Holm over two) | H3 and H4 confirmatory (as drafted), with the low power stated in §12 | (a) Make H3 and H4 secondary and keep a confirmatory family of H1–H2 only (Holm over two); (b) make software the whole paper and the economy-wide H1/H2 secondary | The author named the software groups; the plan's Paper 2 is economy-wide. H3/H4 are expected to be inconclusive |
| Q2 | New-title source; RP item R4 | **Decided 2026-10-28: as proposed.** Public-use write-in samples; R4 resolved; release_calendar.md and revisit_policy.md corrected | The Census public-use write-in samples (2009, 2019, 2024) as the primary title source; R4 resolved this way; full text out of scope | Seek FSRDC access to the full write-in text (months, an application, not free); or drop titles and lead with O\*NET tasks | RC and RP say write-in text is not public; the public-use samples are, on the Census indexes page |
| Q3 | What the layout check may read | **Decided 2026-10-28: as proposed.** Layout check limited to codes, row counts, write-ins per occupation and O\*NET update dates (and domain sources), logged in docs/decisions.md and listed in section 0.2 before the freeze | Column names, codes, row counts, write-ins per occupation code, O\*NET update dates and domain sources; no title or task text matched or classified | Read nothing before the freeze (MDEs then rest on assumptions only); or also read the Census documentation of the samples' design if any is found | Power and design depend on sample size and on how the samples were drawn, which the page does not say |
| Q4 | Margins Δ | **Decided 2026-10-28: as proposed** (H1 log 1.25; H2 0.10; H3 log 1.25; H4a 0.05; H4b 0.03) | H1, H3 log 1.25; H2 0.10 beta units; H4a 0.05; H4b 0.03, with the sources in §2 | H1: log 1.5 (coarser), log 1.1 (finer); H2: 0.05 (a quarter sd) or 0.21 (one sd); H4a: 0.10; H4b: 0.05; or Autor et al.'s augmentation elasticity once checked | Fixed before any data; they set the "no difference of practical size" bar and the economic yardstick |
| Q5 | Reference index for new titles | **Decided 2026-10-28: as proposed** (2002 → 2009, 2016 → 2019, December 2019 → 2024) | Latest edition before each sample: 2002 → 2009, 2016 → 2019, December 2019 → 2024 | One edition (2016) for 2019 and 2024; or the 2022 index for 2024 with the risk that it contains the 2024 titles | Gaps differ (about 7, 3 and 4.5 years); the choice changes what "new" means |
| Q6 | H4 details | **Decided 2026-10-28: as proposed** | Donor placebo groups of three occupations with employment ≥ 50,000; May 2019 official estimates unless BLS MB3 estimates for May 2019 exist at national detail (then MB3, method-consistent with 2025); allow the dry run to read the dispersion (sd only) of 2013→2019 residuals to compute the MDE | Pure assumptions for the MDE; donors from SOC 15 and 17 only; no pre-trend lag control | OEWS changed method in 2021 and is not built for time series |
| Q7 | Postings | **Decided 2026-10-28: as proposed** | No postings in the confirmatory design; Indeed Hiring Lab category indices as descriptive context only | Drop postings entirely; or pursue a licensed source (Lightcast/Revelio via a coauthor or WRDS) as a later extension | The plan names "new titles in postings"; no free title-level source exists |
| Q8 | The rater | **Decided 2026-10-28: as proposed, with an addition:** rating runs on the Spark GPU, shared with another project, only when the author confirms the GPU is free (section 4.4). Models, settings and roles fixed later (2026-11-07; D-2.10 to D-2.13): the temperature 0 of the proposal is superseded | A pinned open-weight model run locally (weights hash in config) as primary, a second open-weight model as secondary; temperature 0, three prompts; no κ threshold | An API model (newer, better, but versions retire and outputs drift); the author rates all new tasks (feasible up to a few hundred); a minimum κ (e.g. 0.4) below which the author rates instead | Look-ahead: the rater knows post-2022 AI; the same rater on both sides of H2 is what keeps θ fair |
| Q9 | Definition of a new task | **Decided 2026-10-28: as proposed** (text diff primary; Emerging Tasks as robustness) | Diff rule (similarity < 80 to the previous release, incumbent-sourced) primary; Emerging Tasks "New" as robustness | Emerging Tasks primary (O\*NET's own tag, but small); embeddings with a cosine threshold | Changes N<sub>new</sub> and so H2's power |
| Q10 | ACS PUMS source | **Decided 2026-10-28: as proposed** | Census site directly (public, no registration) | IPUMS USA (harmonised, but needs the author's registration for IPUMS USA) | Who-loses composition (S7) |
| Q11 | Reinstatement by exposure type (ν<sub>A</sub>, ν<sub>K</sub>) | **Decided 2026-10-28: as proposed** | Report ν by Eloundou exposure tercile only (S9); the augmentation/automation split exploratory, consistent with Paper 3 A9 | Use Eloundou's GPT-4 automation rubric (T0–T4, rated 2023) as a pre-specified secondary split; Webb AI vs software patents; usage-based shares (post-treatment, endogenous) | The plan wants ν by exposure type; no pre-2022 measure splits augmentation from automation |
| Q12 | NAICS 2022 bridge for software publishers and 518 | **Decided 2026-10-28: as proposed** | Use QCEW's published 2022 dual-coded or bridge tables if they exist; otherwise report 5415 only as the industry series and the others pre-2022 and post-2022 separately, never spliced | Splice at the 2021/2022 boundary with a level shift dummy | ES: never splice across a definition change without a bridge |
| Q13 | Exposure unit and weights | **Decided 2026-10-28: as proposed** | Eloundou human beta, standardised with OEWS May 2021 employment, as Paper 3 | Unweighted standardisation across occupations | Keeps β comparable with Paper 3 |
| Q14 | Software R&D tax confound | **Decided 2026-10-28: as proposed** | State it with every H4 and S5 result; no adjustment | Add an industry R&D-intensity control (NSF BRDIS) in robustness | Cannot be separated from AI with these data |
| Q15 | Planned looks | **Decided 2026-10-28: as proposed** | As in §15 (L = 2 for H2, 1 for H4, 1 for H1/H3) | No looks for H1/H3 (no scheduled sample); L = 3 for H2 (to 34.0) | Fixes the Bonferroni α now |

**Follow-up search decisions (D-2.1 to D-2.4), all decided 2026-10-28** (author decision
2026-10-28, follow-up search; docs/research_notes/prior_art_followup_search.md §10, each the
recommended option):

| # | Item | Decision | Where applied |
|---|---|---|---|
| D-2.1 | New task statements that mention AI, ML or LLM tools (Harris 2026) | A fixed keyword flag, frozen with the tag and applied before any rating is read; θ excluding flagged statements primary, as in the approved text; θ on all new statements secondary, outside the Holm family and all BH families, reported in full; the AI-mention list is the one list and replaces the earlier AI-tool rule (author decision 2026-10-28, follow-up decisions on PR #77) | 0.1 step 6, 4.2, 4.3, 6.2, 7, 13, 16 |
| D-2.2 | H2 sample and release | New-task sample by named Domain Source: "Incumbent"; "Occupational Expert", "Analyst" (Task Statements from 30.1) and "AI/SME" (Emerging Tasks from 29.3) excluded and reported separately; last release fixed as 31.0; every Domain Source value tabulated by release, 2019–2026, at layout before any rating | 0.1 step 2, 4.2 |
| D-2.3 | Novelty wording | H2 stays confirmatory and new; novelty sentence with Chen et al. (2026); Chen et al.'s flat within-occupation task mix pre-stated as the comparison if θ ≈ 0; Harris's "four-fifths" point under H2's threats; cite-only rows | 0.2, 4.1, 6.2, 16 |
| D-2.4 | Crane and Soto for H4a | Cite-only, as the counterpart to Bessen; it is the "April 2026 Federal Reserve note on programming jobs" formerly listed as not verified | 16 |

**Dry-run decisions (D-2.5 to D-2.9), decided by the author 2026-11-01 on PR #121** (full dry run on
simulated data, papers/p2_new_work/analysis/dryrun/RESULTS.md; re-check rules fixed before running
in dryrun/DESIGN.md section 10; re-check results 2026-11-02 in dryrun/RECHECK.md):

| # | Item | Decision | Outcome of the re-check | Where applied |
|---|---|---|---|---|
| D-2.5 | H3's placebo-set test had power ≈ 0 at Δ | (a) placebo sets of comparable count (summed 2019 new-title count within a factor 2 of the group's), H3 re-run; fallback fixed in advance: descriptive if power stays unusable | Power at section 12's MDE 1.1: 0.97/0.92 (large, φ 1) but 0.16/0.27 (φ 3) against the 0.80 rule → **H3 descriptive**. Size 0.5–3%, coverage 0.95–1.00 also outside their bands. The 0.80 rule and the factor 2 confirmed by the author 2026-11-02 | 2, 6.3, 7, 12 |
| D-2.6 | H4: bias at employment sd 0.2; power ≤ 0.19 at 2Δ | (c) check the simulation's truth for the aggregate, correct it if wrong; then (b) size-matched triples (summed May 2019 employment within a factor 2); (a) descriptive if power stays unusable | Truth was wrong: the estimand is β<sub>4</sub> + J<sub>g</sub> (aggregation term, 6.4); reporting correction logged. Size-matched: coverage 20/20, power at the MDE 0.88–0.91 → **no fallback**; size 0.0615 in one cell and bias 2.4 MCSE in one cell, accepted and disclosed (author, 2026-11-02); estimand with J<sub>g</sub> kept | 6.4, 12 |
| D-2.7 | S5 pretest recognised the trend-stationary process in 17–20% of replications | (a) both branches always, no pretest headline | — (reporting) | 8 |
| D-2.8 | H1 in the large layout: CR1 coverage 0.918–0.933, permutation test conservative | (a) accept; permutation test of record; measured CR1 coverage beside the interval | — | 7 |
| D-2.9 | H1's β<sub>1</sub> absorbs a software effect | (b) H1 stays the whole-economy gradient; the leakage is disclosed; H3 is the group's test | — | 6.1 |

**Rater decisions (D-2.10 to D-2.13), decided by the author 2026-11-09** after the validation runs
(section 0.2; docs/decisions.md 2026-11-09, author decisions):

| # | Item | Decision | Where applied |
|---|---|---|---|
| D-2.10 | Rater roles | Qwen3.5-122B-A10B (non-thinking, grammar-constrained, settings as pinned) primary; gpt-oss-120b the check, reported beside it; GPT-6 Astra and Fable 5.1 on the 300-item subset exploratory | 4.4, 3.1 |
| D-2.11 | Missing labels | Mode over the wordings with a usable label (exactly one distinct E0–E3 label); no mode among them: the first usable wording's label; missing only if no wording gives a usable label. Replaces "any missing wording makes the item missing" | 4.4; `p2_secondary.modal_label` |
| D-2.12 | Level calibration | Raw labels primary; a preregistered sensitivity maps rater scores to the human scale by SOC major group with the validation set; ranking-based results unaffected; level-based results reported both ways. Specification in 4.4; its choices confirmed by the author 2026-11-09 | 4.4, 6.2, 13 |
| D-2.13 | Determinism | Reported as is: the 200-item rerun differed for both models, size not quantified (labels not saved); the spread across the three wordings is the measured label noise; future reruns save their item-level labels | 4.4, 13; `p2_rater.determinism_record` |
