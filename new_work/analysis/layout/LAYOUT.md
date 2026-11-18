# Paper 2 layout check (preregistration section 0.1, step 2), 2026-11-05

Every Paper 2 source of section 3 was pulled once on 2026-11-05 (`python -m ailabor.ingest.p2`;
sha256 in data/provenance.jsonl) and read by `python -m ailabor.analysis.p2_layout`, which
returns only what step 2 allows: file, sheet and column names; row counts; missingness; codes and
code vintages; the number of write-ins per occupation code; O\*NET update dates per occupation and
the statement counts by Domain Source and release. The full output is `layout.json`; the Domain
Source table is `onet_domain_source_by_release.csv`. No title or task text was printed, matched,
counted or classified; no novelty indicator and no employment or wage value was computed. The
documentation read (the write-in files' "Description" sheets, the index overviews, the ACS
questionnaires' occupation questions, the PUMS occupation code list) is listed below.

BLS OEWS files were **not** pulled: bls.gov answers scripted downloads with HTTP 403 (as for
Paper 3). They are listed under `p2_oews_manual` in config/sources.yaml for the author to save by
browser; their layout step follows.

## ACS write-in samples (H1, H3)

| Sample | Sheet | Rows | Code field (vintage) | Distinct codes | Title field |
|---|---|---|---|---|---|
| 2009 | PublicUse | 9,860 | "OCC Code", Census 2002 codes (based on SOC 2000), written without leading zeros | 442 | OCW1, Q45 "What kind of work was this person doing?" (65 blank) |
| 2019 | PublicUse | 10,449 | "2018 PUMS OCC Code", 2018 PUMS codes | 496 | OCW1, Q42e "What was this person's main occupation?"; OCW2 = duties (Q42f) |
| 2024 | Sheet 1 | 10,381 | "2018 PUMS Occ Code"; 17 values are full Census 2018 codes inside combined PUMS cells (e.g. 0030 legislators inside 0010) | 500 | OCW1, Q42e; OCW2 = duties |

- **Sampling (Description sheets).** 2009: "an initial sample of 10,000 records", records with
  potentially identifying information removed, 9,860 left; coded by clerical coders. 2019: "an
  initial random sample of 11,000 records", records with identifying information "or incomplete
  data" removed, 10,449 left; coded by "clerical coders or autocoder programs". 2024: no
  Description sheet (file dated June 23, 2026); its sampling is undocumented in the file.
- **No weights** in any file (robustness 5 of section 9, "unweighted by sample design if weights
  exist", does not apply).
- **Write-ins per code:** median 8 (2009), 8 (2019), 7 (2024); 185 of the 516 units have fewer than
  5 write-ins in 2019 and 204 in 2024.
- **Questionnaires (4.1 threat).** The 2019 and 2024 occupation questions are word for word the
  same ("What was this person's main occupation? (For example: 4th grade teacher, entry-level
  plumber)" and "Describe this person's most important activities or duties"). The 2009 question
  differs: "What kind of work was this person doing? (For example: registered nurse, personnel
  manager, supervisor of order department, secretary, accountant)". The change falls inside the
  pre-trend window (2009 to 2019), not inside H1's window.

## Units, codes and crosswalks (section 3.2)

- **H1 unit:** the 2018 ACS PUMS occupation code (2018-ACS-PUMS-and-2018-SIPP-Public-Use-
  Occupation-Code-List.xlsx, sheet ACS, whose "Combines:" rows list the Census 2018 and SOC codes
  each combined cell holds). 2024 (and two 2019) codes that are full Census codes are summed into
  their PUMS cell. 516 units appear in 2019 or 2024; 511 carry exposure (dropped: the four military
  codes 9800-9830 and 6115 fishing and hunting workers, which have no OEWS May 2021 employment).
  The 2019 and 2024 PUMS data dictionaries list the same 531 OCCP values.
- **Software group:** PUMS 1010 (15-1251), 1021 (15-1252), 1022 (15-1253): 124 write-ins in 2019,
  144 in 2024. Research scientists 1005 (15-1221): 3 and 3. **Data scientists (15-2051) have no
  code of their own:** PUMS 1240 "Other mathematical science occupations" combines 15-2021
  mathematicians, 15-2041 statisticians, 15-2051 data scientists and 15-2099. The draft config's
  "1220" was operations research analysts (15-2031); it is replaced by 1240 pending the author's
  decision.
- **Exposure on units:** Eloundou human beta (commit 0471612), SOC means weighted by OEWS May 2021
  employment, group means for residual cells (as Paper 3). OEWS publishes some aggregates (13-1020,
  21-1018, 31-1120); their employment is split equally over the PUMS cells under the broad group
  that have none (0510, 0520, 0530, 2001, 2004, 3601, 3602).
- **2009 → units (pre-trend):** Census 2002 → 2010 (the Census crosswalk, completed by the
  "OccCodeChanges" sheet of the 2010 code list for splits and merges it lists, e.g. 3130 registered
  nurses → 3255, 3256, 3257, 3258), 2010 → 2018 (Census crosswalk of 2019-09-26), 2018 → PUMS. 438
  of the 442 codes map (569 pairs; 58 codes split); unmapped: 6930 and the special codes 9950,
  9960, 9990 (101 write-ins).
- **Index editions:** 2002 (occ02.xls, 30,664 rows, 505 Census 2002 codes), 2010 (file of
  2013-08-13, 31,133 rows, 535 Census 2010 codes), September 2016 (31,286 rows, 535 Census 2010
  codes), December 2019 (32,953 rows, 565 Census 2018 codes), 2022 (sheet
  "OccupationIndexWebSept24", 34,539 rows, 565 Census 2018 codes). The index overviews (2019,
  2024) state no convention for dropping location or employer names (4.1).

## O\*NET releases 20.1-31.0 (H2, S1)

- All 44 releases have Task Statements (O\*NET-SOC Code, Task ID, Task, Task Type, Incumbents
  Responding, Date, Domain Source) and Emerging Tasks (Category New/Revision; "Write-in Total"
  dropped from 29.0). Task Statements rows: 19,530 (20.1) to 18,838 (31.0); occupations 974 before
  25.1 and 923 from 25.1 (O\*NET-SOC 2019 taxonomy; the O\*NET 2010-to-2019 crosswalk was pulled).
- **Domain Source values** (onet_domain_source_by_release.csv): Task Statements carry Incumbent,
  Occupational Expert, **Analyst in every release from 20.1** (658 rows in 20.1, 418 in 31.0), and
  **"Analyst - Transition"** from 25.1 (1,353 rows; 169 in 31.0), a value the text did not name;
  Emerging Tasks carry Incumbent, Occupational Expert and AI/SME from 29.3 (55 rows). By the rule of
  4.2, "Analyst - Transition" is excluded from H2 and reported separately (config updated).
  Section 4.2 says Analyst "appears inside the rated Task Statements file from release 30.1";
  the table shows it in every release (text correction for the author).
- **Update dates (metadata):** update events (a Date absent from the previous release) in the
  post window (January 2023 on) touch 445 occupations (releases 28.0: 90, 29.0: 80, 30.0: 78,
  30.1: 1, 31.0: 205); in the pre window 812; 273 occupations have both; no update is dated
  December 2022. These counts are of occupations, not statements, and use the codes as published
  (the taxonomy change at 25.1 is linked only in the loaders).

## QCEW national (S5)

- US000 quarterly 2010Q1-2026Q1 (65 quarters; 2010-2013 from the annual single files, 2014 on from
  the open-data API, which serves no earlier year). Columns as the QCEW open-data layout (own_code,
  industry_code, month1-3_emplvl, avg_wkly_wage, disclosure codes).
- Private (own 5) codes present: 10, 54, 5415, 518, 5182, 518210 in every quarter; software
  publishers are **5112 through 2021Q4 and 513210 from 2022Q1, never both** (no dual-coded or
  bridge quarter in these files). By Q12 (decided 2026-10-28) software publishers and 518 are
  reported pre-2022 and post-2022 separately, never spliced, and 5415 is the industry series.
  One row of the S5 codes per quarter (any ownership) carries a disclosure code.

## ACS PUMS 2019 and 2024 (S7)

- Person files psam_pusa.csv and psam_pusb.csv: 3,239,553 rows (2019, 288 columns) and 3,422,888
  rows (2024, 286 columns); OCCP 530 distinct codes in each; the 80 replicate weights PWGTP1-80
  present.

## OEWS manual files and the H4 units (added 2026-11-05, after the author saved the files)

Files (data/raw/manual/, sha256 in data/provenance.jsonl via `python -m ailabor.ingest.p2
record-manual`): oesm07nat, oesm13nat, oesm19nat, oesm24nat, oesm25nat, oesm19in4, oesm25in4,
oes_2019_hybrid_structure.xlsx, soc_2000_to_2010_crosswalk.xls, soc_2010_to_2018_crosswalk.xlsx
(oesm23nat and oesm24in4 are also in the folder; no section names them, so they are not inputs and
were not read). Layout: oews_layout.json (`python -m ailabor.analysis.p2_layout oews`); codes,
columns, row and missingness counts only; no employment or wage value was read.

- **National files:** one table each (May 2007 `national_May2007_dl.xls`, 823 rows, lower-case
  columns, GROUP blank for detailed rows and "major" otherwise; May 2013 `national_M2013_dl.xls`,
  1,394 rows, OCC_GROUP; May 2019, 1,329 rows, lower-case columns, O_GROUP; May 2024 and May 2025,
  1,403 and 1,401 rows, O_GROUP, extra sheets UpdateTime and an empty Filler). NAICS is one code
  (cross-industry) in the 2019/2024/2025 national files. Detailed codes: 800 (2007), 820 (2013),
  789 (2019), 830 (2025). `oews_national` upper-cases columns, so it reads every vintage.
- **Industry files (oesm19in4, oesm25in4):** nat3d, nat4d, nat5d_6d, natsector, national_owner
  and the owner variants; nat4d has 250 (2019) and 247 (2025) NAICS codes.
- **Structure files:** hybrid structure, sheet "OES2019 Hybrid", header at row 5, 868 rows: OES
  2019 code, 2018 SOC code, OES 2018 code, 2010 SOC code on each row; SOC 2010→2018 crosswalk
  (900 rows), SOC 2000→2010 crosswalk (860 rows).
- **3.2's bracket confirmed:** OES 2019 code 15-1256 combines 2018 SOC 15-1252 and 15-1253.
- **H4 units** (`p2_load.h4_units`; h4_units.csv, h4_units_placebo.csv, h4_units.json): connected
  components of the structure-file links over the vintages used. H4 (May 2013, 2019, 2025): 778
  units, 776 present in all three files (11-1031 and 45-3011 are missing from some files); 749
  units are a single 2025 code. Twelve 2025 OEWS codes are OES hybrid codes rather than 2018 SOC
  codes (13-1020, 13-2020, 21-1018, 25-2052, 25-9045, 29-2010, 31-1120, 39-7010, 47-4090, 51-2028,
  51-2090, 53-1047) and join their hybrid rows; one 2013 code (25-3098) joins its broad group.
  Placebo date (May 2007, 2013, 2019): 751 units, 750 in all three.
- **Software group, finding for the author:** in the placebo set the group is clean (2007:
  15-1021, 15-1031, 15-1032; 2013: 15-1131, 15-1132, 15-1133; 2019: 15-1251, 15-1256). In the H4
  set the strict consistent unit is much wider, because 2018 15-1253 (testers) was carved partly
  out of 2010 15-1199 (computer occupations, all other), which also feeds 13-1082, 15-1243, 15-1255
  and 15-1299, and those in turn link 11-9199 and 13-1199. The software aggregate (two units) then
  has 9 codes in 2013 (11-9199, 13-1199, 15-1131, 15-1132, 15-1133, 15-1134, 15-1141, 15-1199,
  43-9011), 7 in 2019 and 13 in 2025. Section 3.2 says "the finest set that is consistent", which
  this is; whether H4 uses it, or a narrower software unit with the 15-1199 → 15-1253 share
  disclosed as measurement error in the lag, is an author decision (no value was read to inform it).
