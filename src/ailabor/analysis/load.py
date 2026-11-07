"""Paper 2: real-data loaders (preregistration/p2_new_work.md, section 0.1 steps 2 and 6; section 3).

Written after the layout check of 2026-11-05 (papers/p2_new_work/analysis/layout/) and before the
tag, as the Paper 11 lesson requires. Each loader reads the pull of record
(data/raw/<source>/<date>/, sha256 in data/provenance.jsonl) and returns a frame in the shape the
estimators take. **Nothing here computes an outcome**: no title is matched or classified, no
novelty indicator, no employment or wage change. Loaders that return text (write-ins, index
titles, task statements) are called only by `p2_analysis.run_all`, which the guarded runner
`p2_run` reaches only after the prereg-p2-v1 tag; before it, `text_allowed()` refuses them
(the layout check and the shape check use metadata only).

Layout facts these loaders rely on (layout/LAYOUT.md):
- ACS write-ins: sheet PublicUse (2009, 2019) or "Sheet 1" (2024); title field OCW1 (2009: "What
  kind of work was this person doing?", Q45; 2019 and 2024: "What was this person's main
  occupation?", Q42e); OCW2 (duties, 2019 and 2024 only) is not used. 2009 codes are Census 2002
  codes written without leading zeros; 2019 and 2024 carry 2018 PUMS occupation codes.
- Index editions: 2002 (occ02.xls, 2002 codes), 2010 (file of 2013-08-13, 2010 codes), September
  2016 (2010 codes), December 2019 (2018 codes), 2022 (2018 codes).
- O*NET: tab-separated Task Statements and Emerging Tasks in every release 20.1-31.0.
- OEWS: saved by the author in data/raw/manual/ (bls.gov refuses scripts; p2_oews_manual in
  config/sources.yaml); `h4_layout` reads codes and the May 2021 exposure weights only,
  `h4_panel` the values (run only).
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ailabor.analysis import p2_layout as L
from ailabor.build import crosswalks as CW
from ailabor.build import exposure as EXP
from ailabor.utils import io

TAG = "prereg-p2-v1"

WRITEINS = {  # year -> (sheet, code column, title column, code vintage)
    2009: ("PublicUse", "OCC Code", "Occupation Write-in (OCW1)", "census2002"),
    2019: ("PublicUse", "2018 PUMS OCC Code", "Occupation Write-in (OCW1)", "pums2018"),
    2024: ("Sheet 1", "2018 PUMS Occ Code", "Occupation Write-in (OCW1)", "pums2018"),
}
INDEX = {  # edition -> (file, sheet, title column, code column, code vintage)
    "2002": ("occ02.xls", "OCC02_EXCEL", "OCC_TITLE", "OCC_2002", "census2002"),
    "2010": ("2010-occupation-index-08132013.xls", "occ_2011", "2010 OCCUPATION TITLE",
             "2010 Census Occupation Code", "census2010"),
    "2016": ("occupation-index-september-2016.xlsx", "Occupation", "Occupation Description",
             "2010 Census Occupation Codes", "census2010"),
    "2019": ("Alphabetical-Index-of-Occupations-December-2019_Final.xlsx",
             "20191213 Occupation (web)", "Description", "2018 Census Occupation Code",
             "census2018"),
    "2022": ("Census-2022-Occupation-Index_Final.xlsx", "OccupationIndexWebSept24",
             "2022 Occupation Title", "2018 Census Occupation Code", "census2018"),
}
ONET_COLS = {"O*NET-SOC Code": "occ", "Task ID": "task_id", "Task": "text", "Task Type": "task_type",
             "Incumbents Responding": "incumbents", "Date": "date",
             "Domain Source": "domain_source", "Category": "category"}


def has_tag(tag: str = TAG) -> bool:
    import subprocess
    r = subprocess.run(["git", "tag", "--list", tag], cwd=io.ROOT, capture_output=True, text=True,
                       check=False)
    return r.stdout.strip() == tag


def text_allowed() -> None:
    """Title and task text is read only after the freeze (section 0.1 step 2: the layout check
    reads no text)."""
    if not has_tag():
        raise PermissionError(f"title and task text are read only after the {TAG} tag exists")


def pad4(s: pd.Series) -> pd.Series:
    v = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return v.where(~v.str.fullmatch(r"\d{1,4}"), v.str.zfill(4))


def _raw(source: str) -> Path:
    return io.latest_pull(source)


# --------------------------------------------------------------------------- ACS write-ins (4.1)

def _writein_frame(year: int) -> pd.DataFrame:
    sheet, code, title, _ = WRITEINS[year]
    _, d = L.excel_frames(_raw("p2_acs_writeins") / f"pub-io-write-ins-acs{year}.xlsx")[sheet]
    d = d[d[code].notna()]
    return pd.DataFrame({"obs": d.iloc[:, 0].to_numpy(), "code": pad4(d[code]).to_numpy(),
                         "title": d[title].to_numpy(), "year": year})


def writein_counts(year: int) -> pd.Series:
    """n per occupation code: every write-in row with a code (metadata; the layout check printed
    these counts). The valid-title rule of 4.1 (blank, illegible, "same as above") is applied in
    the run, on the text, after the tag."""
    sheet, code, _, _ = WRITEINS[year]
    _, d = L.excel_frames(_raw("p2_acs_writeins") / f"pub-io-write-ins-acs{year}.xlsx")[sheet]
    return pad4(d[code].dropna()).value_counts().sort_index().rename(f"n{year}")


def writein_counts_unit(year: int) -> pd.Series:
    """n per H1 unit (the 2018 PUMS occupation code; section 3.2). 2019 and 2024 codes that are
    full Census 2018 codes inside a combined PUMS cell (the 2024 file has 17, the 2019 file 2)
    are summed into that cell; 2009 counts stay on 2002 codes (allocated in the run, 8)."""
    n = writein_counts(year)
    if year == 2009:
        return n
    m = census2018_to_pums().set_index("census2018").pums
    units = pd.Series(n.index, index=n.index).map(lambda c: c if c in set(m.values) else m.get(c, c))
    return n.groupby(units.values).sum().rename(f"n{year}")


def writeins(year: int) -> pd.DataFrame:
    """obs, code, title (OCW1, raw), year. Text: after the tag only."""
    text_allowed()
    return _writein_frame(year)


# --------------------------------------------------------------------------- index editions (4.1)

def index_edition(edition: str) -> pd.DataFrame:
    """title (raw), code, vintage for one Alphabetical Index edition. Text: after the tag only."""
    text_allowed()
    f, sheet, title, code, vint = INDEX[edition]
    _, d = L.excel_frames(_raw("p2_census_occ_index") / f)[sheet]
    d = d[d[title].notna()]
    return pd.DataFrame({"title": d[title].astype(str).to_numpy(),
                         "code": pad4(d[code].fillna("")).to_numpy(), "vintage": vint})


def reference_editions() -> dict:
    """Section 4.1 [Q5]: R(t) and, for rule (d), the edition before R(t)."""
    from ailabor.analysis.p2_text import config
    c = config()["reference_index"]
    return {int(k): v for k, v in c["R"].items()}, {int(k): v for k, v in c["before_R"].items()}


# --------------------------------------------------------------------------- code crosswalks (3.2)

def _block_pairs(d: pd.DataFrame, a: str, b: str, soc_a: str, soc_b: str) -> pd.DataFrame:
    """Pairs (from, to) from a Census crosswalk sheet. A row with both codes is a pair. Rows with
    one side only form a block (a split lists the old code and then its new codes on the rows
    below; a merge lists the new code and then its old codes); within a block, codes are paired
    when their SOC codes share the minor group (first 4 characters), else all with all."""
    def code(v):
        v = str(v).strip()
        return v if re.fullmatch(r"\d{4}", v) else None

    rows, block = [], []

    def close():
        left = [(c, s) for c, s, side in block if side == "a"]
        right = [(c, s) for c, s, side in block if side == "b"]
        for ca, sa in left:
            hit = [cb for cb, sb in right if str(sa)[:4] == str(sb)[:4]]
            for cb in hit or [cb for cb, _ in right]:
                rows.append((ca, cb))
        block.clear()

    for r in d[[a, b, soc_a, soc_b]].itertuples(index=False):
        ca, cb = code(r[0]), code(r[1])
        if ca and cb:
            close()
            rows.append((ca, cb))
        elif ca:
            block.append((ca, r[2], "a"))
        elif cb:
            block.append((cb, r[3], "b"))
        elif block and pd.isna(r[2]) and pd.isna(r[3]):
            close()
    close()
    return pd.DataFrame(rows, columns=["from", "to"]).drop_duplicates()


def census2002_to_2010() -> pd.DataFrame:
    """Census 2002 -> 2010 codes: the pairs of the Census 2002-2010 crosswalk, completed by the
    "OccCodeChanges" sheet of the 2010 code list for codes the crosswalk leaves without a
    target or with only part of its targets ("Code 3130 split into four codes: 3255, ...",
    "Codes 0200 and 0210 were combined to form code 0205", "Code 8230 changed to 8256")."""
    docs = _raw("p2_census_occ_docs")
    _, d = L.excel_frames(docs / "2002-2010-occ-code-crosswalk.xls")["SOC 2000"]
    pairs = _block_pairs(d, "2002 Census code", "2010 Census Code", "2002 SOC code",
                         "2010 SOC code")
    ch = pd.read_excel(docs / "2010-occ-codes-with-crosswalk-from-2002-2011.xls",
                       sheet_name="OccCodeChanges", header=None, dtype=str)
    extra = []
    for r in ch.itertuples(index=False):
        t = " ".join(str(x) for x in r if pd.notna(x))
        for m in re.finditer(r"Code (\d{4}) split into \w+ codes:\s*([\d,\sand]+)", t):
            extra += [(m.group(1), c) for c in re.findall(r"\d{4}", m.group(2))]
        for m in re.finditer(r"Codes? ([\d,\sand]+?) were combined to form code (\d{4})", t):
            extra += [(c, m.group(2)) for c in re.findall(r"\d{4}", m.group(1))]
        for m in re.finditer(r"Code (\d{4}) changed to (\d{4})", t):
            extra.append((m.group(1), m.group(2)))
    extra = pd.DataFrame(extra, columns=["from", "to"])
    return pd.concat([pairs, extra], ignore_index=True).drop_duplicates()


def census2010_to_2018() -> pd.DataFrame:
    f = io.latest_pull("occ_crosswalks") / "census_2018_occ_codes_and_crosswalk.xlsx"
    raw = pd.read_excel(f, sheet_name="2010 to 2018 Crosswalk ", header=None, dtype=str)
    d = raw.iloc[4:].set_axis([str(c).strip() for c in raw.iloc[3]], axis=1)
    return _block_pairs(d, "2010 Census Code", "2018 Census Code", "2010 SOC code",
                        "2018 SOC Code")


PUMS_LIST = "2018-ACS-PUMS-and-2018-SIPP-Public-Use-Occupation-Code-List.xlsx"


def pums_members() -> pd.DataFrame:
    """The 2018 ACS PUMS occupation code list (sheet ACS): one row per (pums, soc, census) where
    soc is a detailed 2018 SOC code (or the code's own SOC pattern) and census the 2018 Census code
    it covers. A PUMS code that "Combines:" several codes lists them on the rows below it, each
    with its SOC code and "dddd - title" (the Census code); an uncombined code covers itself."""
    raw = pd.read_excel(_raw("p2_census_occ_docs") / PUMS_LIST, sheet_name="ACS", header=None,
                        dtype=str)
    rows, cur = [], None
    for c0, c1, c2 in raw.iloc[:, :3].itertuples(index=False):
        c0, c1, c2 = (str(x).strip() if pd.notna(x) else "" for x in (c0, c1, c2))
        if re.fullmatch(r"\d{4}", c0):
            cur = {"pums": c0, "soc": c1, "title": c2, "members": []}
            rows.append(cur)
        elif cur is not None and not c0 and re.fullmatch(r"\d\d-[\dX]{4}", c1):
            m = re.match(r"(\d{4})\s*-", c2)
            cur["members"].append((c1, m.group(1) if m else None))
        elif c0:
            cur = None
    out = []
    for r in rows:
        if r["members"]:
            out += [(r["pums"], soc, cen or r["pums"], r["title"]) for soc, cen in r["members"]]
        else:
            out.append((r["pums"], r["soc"], r["pums"], r["title"]))
    return pd.DataFrame(out, columns=["pums", "soc", "census", "title"])


def pums2018_codes() -> pd.DataFrame:
    """SOC patterns of the PUMS 2018 cells for ailabor.build.crosswalks.match_soc: census (the
    PUMS code), soc (a member's detailed SOC code, or the cell's own code when uncombined)."""
    m = pums_members()
    return m.rename(columns={"pums": "census_pums"}).assign(census=lambda x: x.census_pums)[
        ["census", "soc", "title"]].drop_duplicates(["census", "soc"]).reset_index(drop=True)


def census2018_to_pums() -> pd.DataFrame:
    """Census 2018 code -> PUMS 2018 code, from the PUMS code list's "Combines:" rows; a Census
    code not listed under another PUMS code is its own PUMS code."""
    m = pums_members()
    x = m[["census", "pums"]].drop_duplicates().rename(columns={"census": "census2018"})
    c18 = CW.census2018_patterns(io.latest_pull("occ_crosswalks")
                                 / "census_2018_occ_codes_and_crosswalk.xlsx")
    rest = c18.loc[~c18.census.isin(x.census2018), "census"].drop_duplicates()
    rest = rest[rest.isin(m.pums)]
    return pd.concat([x, pd.DataFrame({"census2018": rest, "pums": rest})], ignore_index=True)


def to_pums(codes: pd.Series, vintage: str) -> pd.DataFrame:
    """Map codes of a vintage (census2002, census2010, census2018, pums2018) to PUMS 2018 codes:
    from, pums (one row per pair; a split gives several rows)."""
    c = pd.DataFrame({"from": pd.unique(codes.dropna())})
    if vintage == "pums2018":
        return c.assign(pums=c["from"])
    c18p = census2018_to_pums().rename(columns={"census2018": "c18"})
    if vintage == "census2018":
        return c.merge(c18p, left_on="from", right_on="c18")[["from", "pums"]]
    x = census2010_to_2018().rename(columns={"from": "c10", "to": "c18"})
    c18_codes = set(c18p.c18)
    same = pd.DataFrame({"c10": sorted(c18_codes - set(x.c10))})   # unchanged codes
    x = pd.concat([x, same.assign(c18=same.c10)], ignore_index=True)
    if vintage == "census2002":
        x = census2002_to_2010().rename(columns={"from": "c02", "to": "c10"}).merge(x, on="c10")
        key = "c02"
    else:
        key = "c10"
    m = c.merge(x, left_on="from", right_on=key).merge(c18p, on="c18")
    return m[["from", "pums"]].drop_duplicates()


def xwalk_2009(shares: pd.Series) -> pd.DataFrame:
    """Section 3.2: 2002 codes -> PUMS 2018 codes with allocation shares (code02, occ, share).
    shares: employment by PUMS code, 2019 ACS (preregistered; computed in the run) or a stand-in
    in the dry run (labelled). A split's shares are its targets' employment shares; a target
    without employment gets an equal share of the split's remainder."""
    pairs = to_pums(pd.Series(_codes_2009()), "census2002").rename(
        columns={"from": "code02", "pums": "occ"})
    w = pairs.occ.map(shares).astype(float)
    pairs["w"] = w.fillna(0.0)
    tot = pairs.groupby("code02").w.transform("sum")
    k = pairs.groupby("code02").occ.transform("size")
    pairs["share"] = np.where(tot > 0, pairs.w / tot.where(tot > 0, 1.0), 1.0 / k)
    return pairs[["code02", "occ", "share"]]


def _codes_2009() -> list[str]:
    return sorted(writein_counts(2009).index)


# --------------------------------------------------------------------------- exposure (5)

def oews2021_weights() -> pd.Series:
    d = pd.read_csv(io.latest_pull("oews_2021_national") / "national_May2021_dl.csv", dtype=str)
    return EXP.oews_weights(d)


def exposure_pums(measure: str = "eloundou_human_beta",
                  soc_table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Section 5 / 3.2: an exposure measure (default Eloundou human beta, commit 0471612) on PUMS
    2018 codes, the employment-weighted mean of its 6-digit 2018 SOC codes (OEWS May 2021), group
    means for residual codes as in Paper 3; columns occ, raw, emp21, E (standardised,
    employment-weighted mean 0, sd 1). soc_table: soc (2018) + measure columns
    (`soc_scores_2018`); default the Eloundou occupation file."""
    from ailabor.analysis.p2_estimators import standardise
    if soc_table is None:
        occ_level = pd.read_csv(io.latest_pull("eloundou_gpts") / "occ_level.csv")
        soc_table = EXP.eloundou_soc(occ_level)
    soc = soc_table[["soc", measure]].dropna()
    pums = pums2018_codes()
    ident = pd.DataFrame({"census": pums.census.unique(), "occ2010": pums.census.unique()})
    wts = oews2021_weights()
    sc = EXP.to_occ2010(soc, [(pums[["census", "soc"]], ident)], wts, pums.census.unique(), "x")
    sc = sc.rename(columns={"occ2010": "occ", measure: "raw"})[["occ", "raw"]]
    emp = pums_employment(wts, pums)
    d = sc.merge(emp, left_on="occ", right_index=True, how="left")
    d["emp21"] = d.emp21.fillna(0.0)
    d["emp21_imputed"] = d.occ.isin(emp.attrs.get("imputed", []))
    ok = d.raw.notna() & (d.emp21 > 0)
    d["E"] = np.nan
    d.loc[ok, "E"] = standardise(d.loc[ok, "raw"].to_numpy(), d.loc[ok, "emp21"].to_numpy())
    d["major"] = d.occ.map(pums.drop_duplicates("census").set_index("census").soc.str[:2])
    return d


# Section 5 measures (robustness 12) and placebo treatments (section 8), all fixed before 2022.
MEASURES_12 = ("eloundou_gpt4_beta", "elotask_pre2022_human_beta", "aioe", "sml", "webb_ai")
PLACEBO_TREATMENTS = ("webb_robot", "webb_software", "ad_rti", "aioe")


def _soc2010_to_2018(scores: pd.DataFrame) -> pd.DataFrame:
    """2010 SOC scores -> 2018 SOC: each 2018 code takes the unweighted mean of the 2010 codes the
    BLS SOC 2010 -> 2018 crosswalk links to it (Paper 3 routed 2010-vintage measures through
    Census 2010 patterns; on PUMS 2018 cells the crosswalk is the direct route)."""
    x = _structure_pairs()["x1018"].rename(columns={"2010 SOC Code": "soc10",
                                                    "2018 SOC Code": "soc"})
    d = scores.rename(columns={"soc": "soc10"}).merge(x, on="soc10")
    cols = [c for c in scores.columns if c != "soc"]
    return d.groupby("soc", as_index=False)[cols].mean()


def soc_scores_2018() -> pd.DataFrame:
    """Section 5: every exposure measure on 6-digit 2018 SOC: Eloundou human and GPT-4 beta
    (O*NET-SOC 2019 = 2018 SOC), the pre-2022-task recomputation (tasks word-for-word in O*NET
    26.1), AIOE, SML (O*NET 22.0) and Webb v0.1 AI, software and robot scores (2010 SOC, through
    the SOC crosswalk). Treatments only (fixed before 2022); no outcome."""
    elo = EXP.eloundou_soc(pd.read_csv(io.latest_pull("eloundou_gpts") / "occ_level.csv"))
    labels = pd.read_csv(io.latest_pull("eloundou_gpts") / "full_labelset.tsv", sep="\t",
                         index_col=0)
    with zipfile.ZipFile(io.latest_pull("onet_db") / "db_26_1_text.zip") as z:
        t26 = pd.read_csv(z.open("db_26_1_text/Task Statements.txt"), sep="\t")
    pre = EXP.task_scores(labels, EXP.unchanged_since(labels, t26), "elotask_pre2022")
    aioe = pd.read_excel(io.latest_pull("felten_aioe") / "AIOE_DataAppendix.xlsx",
                         sheet_name="Appendix A").rename(columns={"SOC Code": "soc",
                                                                  "AIOE": "aioe"})[["soc", "aioe"]]
    sml_dir = io.latest_pull("bmr_sml")
    with zipfile.ZipFile(sml_dir / "114436-V1.zip") as z:
        ratings = pd.read_csv(z.open("cf_report_DWAS_input.csv"))
        physical = pd.read_csv(z.open("cf_report_DWAS_physical_input.csv"))
    with zipfile.ZipFile(io.latest_pull("onet_db") / "db_22_0_text.zip") as z:
        t2d = pd.read_csv(z.open("db_22_0_text/Tasks to DWAs.txt"), sep="\t")
        tr = pd.read_csv(z.open("db_22_0_text/Task Ratings.txt"), sep="\t")
    sml = EXP.sml_soc(EXP.sml_onet(EXP.sml_dwa(ratings, physical), t2d, tr))[["soc", "sml"]]
    webb = EXP.webb_soc(pd.read_stata(io.latest_pull("webb_patents") / "final_df_out.dta"))
    out = elo[["soc", "eloundou_human_beta", "eloundou_gpt4_beta"]]
    out = out.merge(pre[["soc", "elotask_pre2022_human_beta"]], on="soc", how="outer")
    for t in (_soc2010_to_2018(aioe), _soc2010_to_2018(sml), _soc2010_to_2018(webb)):
        out = out.merge(t, on="soc", how="outer")
    return out


def rti_pums() -> pd.DataFrame:
    """Autor-Dorn RTI (placebo treatment, section 8) on PUMS 2018 cells: occ1990dd task scores to
    Census 2010 codes (their occ2010 -> occ1990dd file), Census 2010 -> PUMS 2018 (to_pums), the
    unweighted mean within a cell as Paper 3 did; standardised with May 2021 weights. Columns occ,
    raw, emp21, E."""
    import io as _io

    from ailabor.analysis.p2_estimators import standardise
    ad = io.latest_pull("autor_dorn_tasks")
    with zipfile.ZipFile(ad / "occ1990dd_task_alm.zip") as z:
        tasks = pd.read_stata(_io.BytesIO(z.read("occ1990dd_task_alm.dta")))
    with zipfile.ZipFile(ad / "occ2010_occ1990dd.zip") as z:
        xw = pd.read_stata(_io.BytesIO(z.read("occ2010_occ1990dd.dta")))
    tasks["rti"] = EXP.rti(tasks.task_abstract, tasks.task_routine, tasks.task_manual).values
    d = xw.assign(c10=xw.occ.astype(int).astype(str).str.zfill(4)).merge(tasks, on="occ1990dd")
    m = to_pums(d.c10, "census2010")
    d = d.merge(m, left_on="c10", right_on="from").groupby("pums").rti.mean()
    base = exposure_pums()[["occ", "emp21"]]
    out = base.assign(raw=base.occ.map(d))
    ok = out.raw.notna() & (out.emp21 > 0)
    out["E"] = np.nan
    out.loc[ok, "E"] = standardise(out.loc[ok, "raw"].to_numpy(), out.loc[ok, "emp21"].to_numpy())
    return out


def exposure_measures_pums() -> dict:
    """{measure: Series E by PUMS code} for robustness 12 and the placebo treatments."""
    soc = soc_scores_2018()
    out = {m: exposure_pums(m, soc).set_index("occ").E
           for m in sorted(set(MEASURES_12 + PLACEBO_TREATMENTS) - {"ad_rti"})}
    out["ad_rti"] = rti_pums().set_index("occ").E
    return out


def oews_pums(year: int) -> pd.DataFrame:
    """OEWS national May `year` employment and mean annual wage on PUMS 2018 cells (section 11
    magnitudes and the 10.8 wage terciles; READ IN THE RUN ONLY for years after 2021).
    Employment: `pums_employment` (aggregates split equally over empty cells of their broad
    group); wage: the employment-weighted mean of the matched SOC codes' mean wages, an imputed
    cell taking its aggregate's wage. Columns emp, wage, indexed by PUMS code."""
    if year == 2021:
        raw = pd.read_csv(io.latest_pull("oews_2021_national") / "national_May2021_dl.csv",
                          dtype=str, encoding="utf-8-sig")
        raw = raw[(raw.O_GROUP == "detailed") & (raw.AREA_TYPE.astype(str) == "1")]
        o = pd.DataFrame({"occ": raw.OCC_CODE.to_numpy(), "emp": _num(raw.TOT_EMP).to_numpy(),
                          "a_mean": _num(raw.A_MEAN).to_numpy()})
    else:
        o = oews_national(year)
    o = o.dropna(subset=["emp"])
    pums = pums2018_codes()
    wts = pd.Series(o.emp.to_numpy(), index=o.occ.to_numpy())
    emp = pums_employment(wts, pums)
    m = CW.match_soc(o.occ, pums[["census", "soc"]])[["soc", "census"]]
    d = o.merge(m, left_on="occ", right_on="soc").dropna(subset=["a_mean"])
    wage = d.groupby("census").apply(lambda g: np.average(g.a_mean, weights=g.emp),
                                     include_groups=False)
    rest = o[~o.occ.isin(m.soc)].dropna(subset=["a_mean"])
    for r in rest.itertuples():
        for cell in emp.attrs.get("imputed", []):
            if cell not in wage.index and any(sc[:6] == r.occ[:6] for sc in
                                              pums.loc[pums.census == cell, "soc"]):
                wage.loc[cell] = r.a_mean
    return pd.DataFrame({"emp": emp, "wage": wage})


def degree_share_2019(persons: pd.DataFrame | None = None) -> pd.Series:
    """Section 10.8: share of employed workers with a bachelor's degree or more (SCHL >= 21),
    2019 ACS PUMS person weights, by PUMS code (READ IN THE RUN ONLY)."""
    p = persons if persons is not None else pums_persons(2019)
    g = p.assign(deg=(p.SCHL.fillna(0).astype(int) >= 21) * p.PWGTP).groupby("OCCP")
    return (g.deg.sum() / g.PWGTP.sum()).rename("degree_share")


def emerging_tasks(last: str | None = None) -> pd.DataFrame:
    """Robustness 6 (4.2): O*NET Emerging Tasks of every release up to `last` (text: after the tag
    only), O*NET-SOC 2019 codes (crosswalk before 25.1), with release, category, date, domain
    source; a statement repeated in later releases is kept at its first release."""
    text_allowed()
    from ailabor.analysis.p2_text import config
    last = last or config()["task_diff"]["last_release"]
    rels = [r for r in onet_releases()
            if tuple(map(int, r.split("."))) <= tuple(map(int, last.split(".")))]
    xw = onet_taxonomy_crosswalk()
    out = []
    for r in rels:
        d = onet_table(r, "Emerging Tasks", text=True)
        if d.empty:
            continue
        if tuple(map(int, r.split("."))) < (25, 1):
            d = d.merge(xw, left_on="occ", right_on="soc2010").drop(columns=["occ", "soc2010"])
            d = d.rename(columns={"soc2019": "occ"})
        out.append(d.assign(date=d.date.astype(str)))
    e = pd.concat(out, ignore_index=True)
    return e.drop_duplicates(["occ", "text"], keep="first").reset_index(drop=True)


def eloundou_task_labels() -> pd.Series:
    """Robustness 8: Eloundou et al.'s human label (E0-E3) by O*NET Task ID."""
    lab = pd.read_csv(io.latest_pull("eloundou_gpts") / "full_labelset.tsv", sep="\t",
                      index_col=0)
    lab = lab.dropna(subset=["Task ID", "human_exposure_agg"])
    return pd.Series(lab.human_exposure_agg.to_numpy(),
                     index=lab["Task ID"].astype(float).astype(int).to_numpy()).groupby(level=0).first()


def pums_employment(wts: pd.Series, pums: pd.DataFrame) -> pd.Series:
    """OEWS May 2021 employment on PUMS 2018 cells. A detailed SOC code goes to its most specific
    PUMS pattern. An OEWS code that no pattern matches (BLS publishes some aggregates, such as
    13-1020, 21-1018 or 31-1120) is split equally across the PUMS cells under its broad group
    (first 6 characters) that have no matched employment; those cells are listed in
    attrs["imputed"]."""
    socs = pd.DataFrame({"soc": wts.index, "emp": wts.values}).dropna()
    m = CW.match_soc(socs.soc, pums[["census", "soc"]])[["soc", "census"]]
    direct = socs.merge(m, on="soc").groupby("census").emp.sum()
    rest = socs[~socs.soc.isin(m.soc)]
    extra, imputed = {}, set()
    for r in rest.itertuples():
        cells = [c for c, s in zip(pums.census, pums.soc)
                 if s[:6] == r.soc[:6] and c not in direct.index]
        for c in cells:
            extra[c] = extra.get(c, 0.0) + r.emp / len(cells)
            imputed.add(c)
    out = direct.add(pd.Series(extra, dtype=float), fill_value=0.0).rename("emp21")
    out.attrs["imputed"] = sorted(imputed)
    return out


def h1_layout_real() -> pd.DataFrame:
    """The real H1 layout (section 13.1: real occupation list, real write-in counts, real
    exposure): one row per PUMS code in the 2019 or 2024 sample with n2019, n2024, E, emp21,
    major and the group dummies S, DS, RS. No outcome."""
    from ailabor.analysis.p2_text import config
    g = config()["groups"]
    n = pd.concat([writein_counts_unit(2019), writein_counts_unit(2024)], axis=1).fillna(0)
    n = n.astype(int)
    n.index.name = "occ"
    d = n.reset_index().merge(exposure_pums(), on="occ", how="left")
    d["S"] = d.occ.isin(g["software_census"]).astype(float)
    d["DS"] = d.occ.isin(g["data_scientists_census"]).astype(float)
    d["RS"] = d.occ.isin(g["research_scientists_census"]).astype(float)
    return d


# --------------------------------------------------------------------------- O*NET (4.2)

def onet_releases() -> list[str]:
    files = sorted(_raw("p2_onet_releases").glob("db_*_text.zip"),
                   key=lambda p: tuple(int(x) for x in re.findall(r"\d+", p.name)[:2]))
    return [".".join(re.findall(r"\d+", p.name)[:2]) for p in files]


def _onet_zip(release: str) -> Path:
    return _raw("p2_onet_releases") / f"db_{release.replace('.', '_')}_text.zip"


def onet_table(release: str, table: str = "Task Statements", text: bool = False) -> pd.DataFrame:
    """One release's Task Statements or Emerging Tasks with the columns of ONET_COLS (renamed).
    text=True adds the statement text (after the tag only)."""
    if text:
        text_allowed()
    with zipfile.ZipFile(_onet_zip(release)) as z:
        m = L._onet_member(z, table)
        if m is None:
            return pd.DataFrame(columns=list(ONET_COLS.values()) + ["release"])
        with z.open(m) as fh:
            cols = fh.readline().decode("utf-8", "replace").rstrip("\r\n").split("\t")
        keep = [c for c in cols if c in ONET_COLS and (text or c != "Task")]
        d = L.onet_read(z, m, usecols=keep)
    d = d.rename(columns=ONET_COLS)
    if "date" in d:
        d["date"] = pd.to_datetime(d.date, format="%m/%Y", errors="coerce").dt.to_period("M")
    return d.assign(release=release)


def onet_statements(last: str | None = None) -> list[tuple[str, pd.DataFrame]]:
    """[(release, Task Statements with text)] in release order up to `last` (31.0, the frozen
    last release; section 4.2), the input of p2_text.update_events/new_tasks."""
    from ailabor.analysis.p2_text import config
    last = last or config()["task_diff"]["last_release"]
    rels = [r for r in onet_releases()
            if tuple(map(int, r.split("."))) <= tuple(map(int, last.split(".")))]
    xw = onet_taxonomy_crosswalk()
    out = []
    for r in rels:
        d = onet_table(r, text=True).assign(date=lambda x: x.date.astype(str))
        if tuple(map(int, r.split("."))) < (25, 1):      # O*NET-SOC 2010 taxonomy (3.2)
            d = d.merge(xw, left_on="occ", right_on="soc2010").drop(columns=["occ", "soc2010"])
            d = d.rename(columns={"soc2019": "occ"})
        out.append((r, d))
    return out


def onet_taxonomy_crosswalk() -> pd.DataFrame:
    """O*NET-SOC 2010 -> 2019 codes (section 3.2; a 2010 code with several 2019 codes is
    listed under each, so the release before 25.1 can serve as "the release before" an update)."""
    d = pd.read_csv(_raw("p2_onet_releases") / "onet_2010_to_2019_crosswalk.csv", dtype=str)
    return pd.DataFrame({"soc2010": d["O*NET-SOC 2010 Code"], "soc2019": d["O*NET-SOC 2019 Code"]}
                        ).dropna().drop_duplicates()


def onet_update_layout() -> pd.DataFrame:
    """Metadata only: occupations x release with the set of Date values (no text)."""
    rows = []
    for r in onet_releases():
        d = onet_table(r)
        for occ, g in d.groupby("occ"):
            rows.append({"release": r, "occ": occ, "dates": sorted(set(g.date.astype(str)))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- OEWS (6.4)

def _manual(fname: str) -> Path:
    p = io.paths()["raw"] / "manual" / fname
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: the author saves it by browser "
                                "(config/sources.yaml p2_oews_manual; bls.gov refuses scripts)")
    return p


def oews_national(year: int) -> pd.DataFrame:
    """OEWS national May `year`: occ (OCC_CODE), title, group, emp, a_mean. Detailed rows only
    (group 'detailed', or blank in the files before 2011). Values '*', '**', '#' are missing.
    Written to the documented BLS layout; checked against the real files at their layout step."""
    p = _manual(f"oesm{year % 100:02d}nat.zip")
    with zipfile.ZipFile(p) as z:
        m = [n for n in z.namelist() if re.search(r"national.*\.(xlsx?|csv)$", n, re.IGNORECASE)
             and "field" not in n.lower()]
        if not m:
            raise ValueError(f"no national table in {p.name}: {z.namelist()}")
        with z.open(m[0]) as fh:
            d = (pd.read_excel(fh, dtype=str) if m[0].lower().endswith(("xls", "xlsx"))
                 else pd.read_csv(fh, dtype=str))
    d.columns = [str(c).strip().upper() for c in d.columns]
    grp = next((c for c in ("O_GROUP", "OCC_GROUP", "GROUP") if c in d), None)
    if grp is not None:
        g = d[grp].fillna("").str.strip().str.lower()
        d = d[(g == "detailed") | ((g == "") & ~d.OCC_CODE.str.endswith("0000"))]
    if "AREA_TYPE" in d:
        d = d[d.AREA_TYPE.astype(str).str.strip() == "1"]
    if "NAICS" in d:
        d = d[d.NAICS.astype(str).str.strip().isin(["000000", "0"])]

    def num(s):
        return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")

    return pd.DataFrame({"occ": d.OCC_CODE.str.strip().to_numpy(), "title": d.OCC_TITLE.to_numpy(),
                         "emp": num(d.TOT_EMP).to_numpy(), "a_mean": num(d.A_MEAN).to_numpy()})


# --------------------------------------------------------------------------- H4 units (3.2)

OEWS_VINTAGE = {2007: "2000", 2013: "2010", 2019: "h19", 2024: "2018", 2025: "2018"}
SOFTWARE_2018 = ("15-1251", "15-1252", "15-1253")
_CODE_COLS = {"OCC_CODE", "O_GROUP", "OCC_GROUP", "GROUP", "AREA_TYPE"}


def oews_codes(year: int) -> list[str]:
    """Detailed occupation codes of OEWS national May `year`. Only the code, group and area-type
    columns are read (no value column). Detailed = O_GROUP/OCC_GROUP 'detailed', or blank and
    not a major code (2007)."""
    p = _manual(f"oesm{year % 100:02d}nat.zip")
    with zipfile.ZipFile(p) as z:
        m = [n for n in z.namelist() if re.search(r"national.*\.(xlsx?|csv)$", n, re.IGNORECASE)
             and "field" not in n.lower()]
        with z.open(m[0]) as fh:
            d = pd.read_excel(fh, dtype=str,
                              usecols=lambda c: str(c).strip().upper() in _CODE_COLS)
    d.columns = [str(c).strip().upper() for c in d.columns]
    grp = next(c for c in ("O_GROUP", "OCC_GROUP", "GROUP") if c in d)
    g = d[grp].fillna("").str.strip().str.lower()
    d = d[(g == "detailed") | ((g == "") & ~d.OCC_CODE.str.endswith("0000"))]
    if "AREA_TYPE" in d:
        d = d[d.AREA_TYPE.astype(str).str.strip() == "1"]
    return sorted(d.OCC_CODE.str.strip().unique())


def _structure_pairs() -> dict:
    """Code links from the BLS structure files (code columns only): the OES 2019 hybrid
    structure (OES 2019 code, 2018 SOC, 2010 SOC on each row) and the SOC 2010 -> 2018 and
    2000 -> 2010 crosswalks, as frames of code pairs (rows without two valid codes dropped)."""
    fr = L.excel_frames(_manual("oes_2019_hybrid_structure.xlsx"))
    _, hy = next(v for k, v in fr.items() if "hybrid" in k.lower())
    hy = hy[["OES 2019 Estimates Code", "2018 SOC Code", "2010 SOC Code"]]
    _, x1018 = next(iter(L.excel_frames(_manual("soc_2010_to_2018_crosswalk.xlsx")).values()))
    x1018 = x1018[["2010 SOC Code", "2018 SOC Code"]]
    _, x0010 = next(iter(L.excel_frames(_manual("soc_2000_to_2010_crosswalk.xls")).values()))
    x0010 = x0010[["2000 SOC code", "2010 SOC code"]]
    ok = r"^\d{2}-\d{4}$"

    def clean(d):
        d = d.astype(str).apply(lambda s: s.str.strip())
        return d[d.apply(lambda s: s.str.match(ok)).all(axis=1)].drop_duplicates()
    return {"hybrid": clean(hy), "x1018": clean(x1018), "x0010": clean(x0010)}


def h4_units(years: tuple = (2013, 2019, 2025)) -> dict:
    """Section 3.2: the finest set of occupation units consistent across the OEWS files of
    `years` (H4: May 2013 (2010 SOC), May 2019 (hybrid), May 2025 (2018 SOC); the H4 placebo
    date (8): May 2007 (2000 SOC), May 2013, May 2019), built from the BLS structure files and
    the files' code lists only, before any value is read.

    Nodes are (vintage, code); edges are the structure-file links (a hybrid row links its OES
    2019 code, 2018 SOC code and 2010 SOC code pairwise; the SOC crosswalks link 2010-2018 and
    2000-2010). A unit is a connected component over the vintages of `years`. A 2018-SOC-era
    OEWS code that is not a 2018 SOC code but is an OES 2019 hybrid code (such as 21-1018 or
    13-1020) is linked to that hybrid code (so to the 2018 codes its hybrid rows list); any other
    OEWS detailed code the structure files do not list is linked to every listed code of its
    vintage with the same first five digits (its broad group). Returns the
    unit table (year, vintage, code, unit, in_all_years), the prefix links, the file codes left
    unlinked, and the software unit's members by year."""
    import networkx as nx
    P = _structure_pairs()
    gr = nx.Graph()
    for a, b, c in P["hybrid"].itertuples(index=False):
        gr.add_edge(("h19", a), ("2018", b))
        gr.add_edge(("2018", b), ("2010", c))
        gr.add_edge(("h19", a), ("2010", c))          # same row: kept when 2018 is not used
    for a, b in P["x1018"].itertuples(index=False):
        gr.add_edge(("2010", a), ("2018", b))
    for a, b in P["x0010"].itertuples(index=False):
        gr.add_edge(("2000", a), ("2010", b))
    file_codes = {y: oews_codes(y) for y in years}
    vint = {OEWS_VINTAGE[y] for y in years}
    listed = {v: {c for (vv, c) in gr.nodes if vv == v} for v in OEWS_VINTAGE.values()}
    by_prefix, by_hybrid = {}, {}
    for y, cs in file_codes.items():
        v = OEWS_VINTAGE[y]
        for c in cs:
            if (v, c) in gr:
                continue
            if v == "2018" and ("h19", c) in gr:     # an OES hybrid code kept by OEWS after 2019
                by_hybrid[f"{y}:{c}"] = sorted(x for (vv, x) in gr[("h19", c)] if vv == "2018")
                gr.add_edge((v, c), ("h19", c))
                continue
            sib = sorted(x for x in listed[v] if x[:6] == c[:6])
            by_prefix[f"{y}:{c}"] = sib
            gr.add_node((v, c))
            for s in sib:
                gr.add_edge((v, c), (v, s))
    sub = gr.subgraph([n for n in gr.nodes if n[0] in vint])
    comp = {}
    for i, cc in enumerate(sorted(nx.connected_components(sub), key=lambda s: sorted(s)[0])):
        for n in cc:
            comp[n] = i
    rows = []
    for y, cs in file_codes.items():
        v = OEWS_VINTAGE[y]
        rows += [{"year": y, "vintage": v, "code": c, "unit": comp[(v, c)]} for c in cs]
    t = pd.DataFrame(rows)
    t["in_all_years"] = t.unit.map(t.groupby("unit").year.nunique()) == len(years)
    sw = None
    if OEWS_VINTAGE[years[-1]] == "2018" or 2019 in years:
        su = sorted({comp[(v, c)] for v in vint for c in SOFTWARE_2018 if (v, c) in comp}
                    | {comp[("h19", c)] for c in ("15-1256",) if ("h19", c) in comp})
        sw = {"units": su, "members": {int(y): sorted(g.code) for y, g in
                                       t[t.unit.isin(su)].groupby("year")}}
    return {"table": t, "linked_by_hybrid": by_hybrid, "linked_by_prefix": by_prefix,
            "unlinked": sorted(k for k, v in by_prefix.items() if not v), "software": sw,
            "n_units": int(t.unit.nunique()),
            "n_units_all_years": int(t[t.in_all_years].unit.nunique()),
            "codes_per_year": {int(y): len(c) for y, c in file_codes.items()}}


def _to_2018(units: dict) -> dict:
    """2018 SOC codes behind each H4 unit (for exposure and the May 2021 weights only): 2018-SOC
    file codes as they are; OES 2019 hybrid codes through the hybrid structure; 2010 codes through
    the SOC 2010 -> 2018 crosswalk; 2000 codes through 2000 -> 2010 -> 2018."""
    P = _structure_pairs()
    hy = P["hybrid"].groupby("OES 2019 Estimates Code")["2018 SOC Code"].apply(set).to_dict()
    x18 = P["x1018"].groupby("2010 SOC Code")["2018 SOC Code"].apply(set).to_dict()
    x10 = P["x0010"].groupby("2000 SOC code")["2010 SOC code"].apply(set).to_dict()
    out: dict = {}
    for r in units["table"].itertuples():
        if r.vintage == "2018":
            cs = {r.code} | hy.get(r.code, set())
        elif r.vintage == "h19":
            cs = hy.get(r.code, set())
        elif r.vintage == "2010":
            cs = x18.get(r.code, set())
        else:
            cs = set().union(*[x18.get(c, set()) for c in x10.get(r.code, set())] or [set()])
        out.setdefault(int(r.unit), set()).update(cs)
    return out


def _unit_of(units: dict, soc2018: list[str]) -> list[int]:
    """Units holding any of the 2018 SOC codes (via _to_2018)."""
    m = _to_2018(units)
    return sorted(u for u, cs in m.items() if cs & set(soc2018))


def h4_layout(years: tuple = (2013, 2019, 2025), measure: str = "eloundou_human_beta",
              software: str = "strict") -> dict:
    """Section 6.4 / 3.2 layout of H4 on the consistent units of `years` (h4_units), units in all
    the years only: exposure E per unit (May 2021 employment-weighted mean of Eloundou human beta
    over the unit's 2018 SOC codes; a unit of residual codes only takes Paper 3's group fill, the
    broad, else minor, else major group's mean; then standardised over units with emp21
    weights; units without May 2021 employment drop out and are listed), emp21 (May
    2021 employment, the exposure weights; not an outcome), the member codes by year, and the
    group units: the software unit (strict, author decision 2026-11-05; config h4.software_unit),
    data scientists (15-2051) and research scientists (15-1221) for S6. No OEWS value of `years`
    is read here. software="narrow" gives the preregistered robustness layout (author decision
    2026-11-06; `narrow_software`)."""
    from ailabor.analysis.p2_estimators import standardise
    from ailabor.analysis.p2_text import config
    g = config()["groups"]
    if config().get("h4", {}).get("software_unit", "strict") != "strict":
        raise ValueError("the record is the strict software unit (author decision 2026-11-05)")
    U = h4_units(years)
    t = U["table"][U["table"].in_all_years]
    occ_level = pd.read_csv(io.latest_pull("eloundou_gpts") / "occ_level.csv")
    score = EXP.eloundou_soc(occ_level).set_index("soc")[measure]
    wts = oews2021_weights()
    m = _to_2018(U)
    rows = []
    for u in sorted(t.unit.unique()):
        cs = m.get(int(u), set()) | set(t[(t.unit == u) & (t.vintage == "2018")].code)
        e = wts.reindex(sorted(cs)).dropna()
        sc = score.reindex(e.index).dropna()
        raw, width = np.nan, 7
        if len(sc) and e[sc.index].sum() > 0:
            raw = float(np.average(sc, weights=e[sc.index]))
        else:                    # residual codes only: Paper 3's group fill (EXP.group_fill)
            for width in (6, 5, 3):
                hit = score[score.index.str[:width].isin({c[:width] for c in cs})]
                if len(hit):
                    wv = wts.reindex(hit.index)
                    wv = wv.fillna(wv.mean()).fillna(1.0)
                    raw = float(np.average(hit, weights=wv))
                    break
        rows.append({"occ": int(u), "raw": raw, "emp21": float(e.sum()), "n_soc2018": len(cs),
                     "e_group_width": width})
    d = pd.DataFrame(rows).set_index("occ")
    ok = d.raw.notna() & (d.emp21 > 0)
    d["E"] = np.nan
    d.loc[ok, "E"] = standardise(d.loc[ok, "raw"].to_numpy(), d.loc[ok, "emp21"].to_numpy())
    members = {int(y): t[t.year == y].groupby("unit").code.apply(list).to_dict() for y in years}
    sw = sorted(set(U["software"]["units"]) & set(d.index)) if U["software"] else []
    groups = {"software": sw,
              "data_scientists": [u for u in _unit_of(U, g["data_scientists_soc"]) if u in d.index],
              "research_scientists": [u for u in _unit_of(U, g["research_scientists_soc"])
                                      if u in d.index]}
    lay = {"units": d, "members": members, "groups": groups, "years": tuple(years),
           "dropped_no_exposure": sorted(d.index[~ok]),
           "software_members": U["software"]["members"] if U["software"] else None,
           "n_units_all_years": int(d.shape[0])}
    if software == "narrow":
        codes = {int(y): v for y, v in config()["h4"]["narrow_software"].items()}
        s18 = sorted(set(codes[max(codes)]))          # the 2018 SOC codes of the narrow unit
        e = wts.reindex(s18).dropna()
        sc = score.reindex(e.index).dropna()
        lay = narrow_software(lay, {y: codes[y] for y in years},
                              float(np.average(sc, weights=e[sc.index])), float(e.sum()))
    return lay


def narrow_software(lay: dict, codes: dict, raw: float, emp21: float) -> dict:
    """H4 robustness (author decision 2026-11-06): the narrow software-only unit. The strict
    software units are replaced by one unit made of the listed codes of each year (2013: 15-1131,
    15-1132, 15-1133; 2019: 15-1251, 15-1256; 2025: 15-1251, 15-1252, 15-1253; config
    h4.narrow_software), with exposure `raw` and May 2021 employment `emp21` from its 2018 SOC
    codes; the strict units' other codes are left out of this run (not consistent over time once
    the software codes are removed), listed in `narrow_dropped_codes`. E is re-standardised."""
    from ailabor.analysis.p2_estimators import standardise
    old = lay["groups"]["software"]
    d = lay["units"].drop(index=old).copy()
    nid = int(max(lay["units"].index)) + 1
    d.loc[nid, ["raw", "emp21"]] = [raw, emp21]
    ok = d.raw.notna() & (d.emp21 > 0)
    d["E"] = np.nan
    d.loc[ok, "E"] = standardise(d.loc[ok, "raw"].to_numpy(), d.loc[ok, "emp21"].to_numpy())
    members, dropped = {}, {}
    for y, mm in lay["members"].items():
        mm = {u: c for u, c in mm.items() if u not in old}
        mm[nid] = list(codes[y])
        members[y] = mm
        strict = {c for u in old for c in lay["members"][y].get(u, [])}
        dropped[y] = sorted(strict - set(codes[y]))
    return {**lay, "units": d, "members": members,
            "groups": {**lay["groups"], "software": [nid]}, "narrow_dropped_codes": dropped,
            "software_unit": "narrow"}


def h4_panel(lay: dict) -> pd.DataFrame:
    """Section 6.4 values (READ IN THE RUN ONLY): OEWS national employment and annual mean wage of
    each unit in each year of the layout: employment summed over the member codes, the mean wage
    the employment-weighted mean of members' mean wages. A unit with any member missing employment
    in any year is dropped (counted in attrs); for wages, likewise any member missing its mean
    wage (attrs). Columns emp{yy}, wage{yy}, emp21, E, indexed by unit."""
    d = lay["units"][["E", "emp21"]].copy()
    bad_emp, bad_wage = set(), set()
    for y in lay["years"]:
        o = oews_national(y).set_index("occ")
        yy = f"{y % 100:02d}"
        emp, wage = {}, {}
        for u, cs in lay["members"][y].items():
            r = o.reindex(cs)
            if r.emp.isna().any():
                bad_emp.add(u)
            if r.a_mean.isna().any():
                bad_wage.add(u)
            emp[u] = r.emp.sum()
            ok = r.emp.notna() & r.a_mean.notna()
            wage[u] = float(np.average(r.a_mean[ok], weights=r.emp[ok])) if ok.any() else np.nan
        d[f"emp{yy}"] = pd.Series(emp)
        d[f"wage{yy}"] = pd.Series(wage)
    d = d[d.E.notna()]
    d.attrs["dropped_emp_missing"] = sorted(bad_emp & set(d.index))
    d.attrs["wage_missing"] = sorted(bad_wage & set(d.index))
    return d


# --------------------------------------------------------------------------- robustness 10 (6.5)

# NAICS 2017 codes of the S5 industry set in the OEWS May 2019 industry file (nat4d): software
# publishers 5112 (513210 is its NAICS 2022 successor, not in the 2019 file), 518 (= 5182 in NAICS
# 2017) and 5415 (author decision 2026-11-07; config h4.tech_share).
TECH_NAICS_2019 = ("511200", "518200", "541500")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def oews_industry_2019(cols: tuple = ("naics", "own_code", "occ_code", "o_group", "tot_emp"),
                       naics: tuple = TECH_NAICS_2019) -> pd.DataFrame:
    """Detailed-occupation rows of the OEWS May 2019 4-digit industry file (oesm19in4.zip,
    nat4d_M2019_dl.xlsx) for the listed NAICS codes, as strings (columns lower-case)."""
    p = _manual("oesm19in4.zip")
    with zipfile.ZipFile(p) as z:
        m = next(n for n in z.namelist() if re.search(r"nat4d_M2019_dl\.xlsx$", n))
        with z.open(m) as fh:
            d = pd.read_excel(fh, dtype=str, usecols=lambda c: str(c).strip().lower() in cols)
    d.columns = [str(c).strip().lower() for c in d.columns]
    d = d[d.naics.str.strip().isin(naics) & (d.o_group.str.strip().str.lower() == "detailed")]
    return d.assign(naics=d.naics.str.strip(), occ_code=d.occ_code.str.strip())


def tech_share_layout(lay: dict) -> dict:
    """Dry run of robustness 10 (keys and shapes only; no share is computed): rows by NAICS and
    ownership, duplicate (NAICS, occupation) keys, cells whose employment is not released ('**'),
    and how many May 2019 member codes of the H4 units appear in the industry rows and in the
    national file's code list."""
    d = oews_industry_2019(cols=("naics", "own_code", "occ_code", "o_group", "tot_emp"))
    members = sorted({c for cs in lay["members"][2019].values() for c in cs})
    nat = set(oews_codes(2019))
    return {"rows_by_naics_own": {f"{k[0]}/{k[1]}": int(v) for k, v in
                                  d.groupby(["naics", "own_code"]).size().items()},
            "duplicate_keys": int(d.duplicated(["naics", "occ_code"]).sum()),
            "not_released_cells": int(_num(d.tot_emp).isna().sum()),
            "member_codes_2019": len(members),
            "member_codes_in_industry_rows": len(set(members) & set(d.occ_code)),
            "member_codes_in_national": len(set(members) & nat),
            "units": len(lay["members"][2019])}


def tech_share(lay: dict, national: pd.DataFrame | None = None,
               industry: pd.DataFrame | None = None) -> pd.Series:
    """Robustness 10 covariate (READ IN THE RUN ONLY): each H4 unit's May 2019 employment share
    in the S5 industry set = sum over its May 2019 member codes of their employment in NAICS
    5112, 5182 and 5415 / their national (all-industry) May 2019 employment. A member with no row
    in an industry has 0 there; a cell whose employment is not released ('**') counts as 0 and is
    counted in attrs["not_released"]. Units whose national employment is missing get NaN (they
    already drop from H4). The aggregated software unit and placebo triples take the May 2019
    employment-weighted mean (p2_estimators.aggregate_units), which equals their pooled share."""
    ind = industry if industry is not None else oews_industry_2019()
    nat = (national if national is not None else oews_national(2019)).set_index("occ").emp
    if ind.duplicated(["naics", "occ_code"]).any():
        raise ValueError("duplicate (NAICS, occupation) rows in the industry file")
    e = _num(ind.tot_emp)
    tech = e.fillna(0.0).groupby(ind.occ_code.to_numpy()).sum()
    out = {}
    for u, cs in lay["members"][2019].items():
        den = nat.reindex(cs)
        out[u] = (float(tech.reindex(cs).fillna(0.0).sum() / den.sum())
                  if den.notna().all() and den.sum() > 0 else np.nan)
    s = pd.Series(out, name="ctrl_tech_share")
    s.attrs["not_released"] = int(e.isna().sum())
    return s


# --------------------------------------------------------------------------- QCEW (S5, 10.5)

QCEW_COLS = ("own_code", "industry_code", "month1_emplvl", "month2_emplvl", "month3_emplvl",
             "avg_wkly_wage", "total_qtrly_wages", "disclosure_code")


def qcew_long(industries: tuple = L.QCEW_S5) -> pd.DataFrame:
    """All S5 rows of the QCEW pull in one pass (US000, every quarter, every ownership): quarter,
    own, industry, emp (mean of the three monthly levels), wage (average weekly wage), wages
    (total quarterly wages), disclosed (no disclosure code). Values: loaded by the dry run for
    keys and shapes only; estimates in the run only."""
    files = [p for p in _raw("p2_qcew_us").iterdir() if p.suffix in (".csv", ".zip")]
    parts = []
    for lab, d in L.qcew_quarters(files):
        y, q = lab.split("q")
        r = d[d.industry_code.str.strip().isin(industries)]
        dc = r["disclosure_code"] if "disclosure_code" in r else pd.Series("", index=r.index)
        parts.append(pd.DataFrame({
            "quarter": pd.Period(f"{y}Q{q}", "Q"), "own": r.own_code.str.strip(),
            "industry": r.industry_code.str.strip(),
            "emp": np.mean([_num(r[f"month{i}_emplvl"]) for i in (1, 2, 3)], axis=0),
            "wage": _num(r.avg_wkly_wage), "wages": _num(r.total_qtrly_wages),
            "disclosed": dc.fillna("").astype(str).str.strip().isin(["", "nan"])}))
    return (pd.concat(parts, ignore_index=True).sort_values(["industry", "own", "quarter"])
            .reset_index(drop=True))


def cpi_quarterly() -> pd.Series:
    """CPI-U NSA (CPIAUCNS), quarterly mean of the three months (S5 real wages), PeriodIndex."""
    d = pd.read_csv(io.latest_pull("fred_cpi") / "CPIAUCNS.csv")
    d.columns = ["date", "cpi"]
    d["q"] = pd.to_datetime(d.date).dt.to_period("Q")
    g = d.groupby("q").cpi
    return g.mean()[g.size() == 3]


def qcew_series(industry: str, own: str = "5") -> pd.DataFrame:
    """QCEW national quarterly for one NAICS code and ownership (5 = private): quarter (Period),
    emp (mean of the three monthly employment levels), wage (average weekly wage), disclosed
    (False where suppressed). Values: read in the run only."""
    rows = []
    files = [p for p in _raw("p2_qcew_us").iterdir() if p.suffix in (".csv", ".zip")]
    for lab, d in L.qcew_quarters(files):
        y, q = lab.split("q")
        r = d[(d.industry_code == industry) & (d.own_code == own)]
        if r.empty:
            continue
        r = r.iloc[0]
        emp = np.mean([float(r[f"month{i}_emplvl"]) for i in (1, 2, 3)])
        rows.append({"quarter": pd.Period(f"{y}Q{q}", "Q"), "emp": emp,
                     "wage": float(r["avg_wkly_wage"]),
                     "disclosed": str(r.get("disclosure_code", "") or "").strip() in ("", "nan")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ACS PUMS (S7, 10.7)

PUMS_COLS = ["SERIALNO", "SPORDER", "OCCP", "ESR", "AGEP", "SCHL", "SEX", "RAC1P", "HISP",
             "DIVISION", "PWGTP"] + [f"PWGTP{i}" for i in range(1, 81)]


def pums_persons(year: int, chunksize: int = 500_000) -> pd.DataFrame:
    """Employed persons (ESR 1, 2, 4, 5) with an occupation code, the S7 columns and the 80
    replicate weights. Values: read in the run only."""
    p = _raw("p2_acs_pums") / f"csv_pus_{year}.zip"
    out = []
    with zipfile.ZipFile(p) as z:
        for n in sorted(m for m in z.namelist() if m.lower().endswith(".csv")):
            with z.open(n) as fh:
                for ch in pd.read_csv(fh, usecols=PUMS_COLS, dtype={"OCCP": str, "SERIALNO": str},
                                      chunksize=chunksize):
                    out.append(ch[ch.ESR.isin([1, 2, 4, 5]) & ch.OCCP.notna()])
    d = pd.concat(out, ignore_index=True)
    d["OCCP"] = pad4(d.OCCP)
    return d


# --------------------------------------------------------------------------- CPI

def cpi_may() -> dict:
    """CPI-U NSA (CPIAUCNS) for May of each year, for real wages (6.4)."""
    d = pd.read_csv(io.latest_pull("fred_cpi") / "CPIAUCNS.csv")
    d.columns = ["date", "cpi"]
    d["date"] = pd.to_datetime(d.date)
    may = d[d.date.dt.month == 5]
    return {f"{y % 100:02d}": float(v) for y, v in zip(may.date.dt.year, may.cpi)}
