"""Paper 2, section 0.1 step 2: the layout check, before any outcome is computed [Q3].

`report(paths)` reads each pulled file and returns ONLY what step 2 allows:
  - file, zip-member and sheet names; column names; the header row of an Excel table (a position);
  - row counts and missingness counts per column;
  - codes and code vintages: the distinct values of code columns (a column whose name suggests a
    code AND whose values all look like codes, `CODE_RE`; a column that fails the test is listed
    as skipped and its values are never read out);
  - for the ACS write-in samples only, the number of write-ins per Census occupation code (needed
    for the power calculation, not an outcome);
  - for O*NET releases: update dates per occupation (the set of Date values of each occupation's
    Task Statements), and the table of statement counts by Domain Source value and release for
    Task Statements and Emerging Tasks; the distinct labels of Task Type and Category;
  - for QCEW: which of the S5 industry codes are present in each quarter, by ownership code, and
    how many of their rows are suppressed (disclosure code set): metadata, no value;
  - for the ACS PUMS person files: column names, the row count and the distinct OCCP codes.
It never prints, matches, counts or classifies any title or task text, computes no novelty
indicator and reads no employment, wage or count value (columns are never summarised).

Run: python -m ailabor.analysis.p2_layout [--out DIR]   (all p2 pulls of record)
     python -m ailabor.analysis.p2_layout oews             (OEWS manual files + H4 units)
     python -m ailabor.analysis.p2_layout FILE [FILE ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

from ailabor.utils import io

CODE_HINTS = ("code", "occp", "socp", "naics", "own_code", "agglvl", "soc", "census", "occ ",
              "occ_")
CODE_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.\-]{0,11}$")
# a code is short, has no spaces and contains a digit; title text fails on one of these
TEXT_COLUMNS = ("title", "task", "description", "entry", "write", "text", "name")
QCEW_S5 = ("10", "54", "5415", "5112", "513210", "518", "5182", "518210")
ONET_TABLES = ("Task Statements", "Emerging Tasks")
OUT = io.ROOT / "papers" / "p2_new_work" / "analysis" / "layout"


def _is_code_col(name: str) -> bool:
    n = name.lower() + " "
    return any(h in n for h in CODE_HINTS) and not any(t in n for t in TEXT_COLUMNS)


def codes(s: pd.Series) -> list[str] | None:
    """Distinct values if every non-missing value looks like a code; else None (never read out)."""
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    if v.empty or not v.map(lambda x: bool(CODE_RE.match(x)) and any(ch.isdigit() for ch in x)).all():
        return None
    return sorted(v.unique())


def frame_layout(df: pd.DataFrame, with_codes: bool = True) -> dict:
    out = {"columns": [str(c) for c in df.columns], "rows": len(df),
           "missing": {str(c): int(df[c].isna().sum()) for c in df.columns}}
    if with_codes:
        out["codes"], out["skipped_code_columns"] = {}, []
        for c in df.columns:
            if _is_code_col(str(c)):
                v = codes(df[c])
                if v is None:
                    out["skipped_code_columns"].append(str(c))
                else:
                    out["codes"][str(c)] = {"n_distinct": len(v), "values": v}
    return out


def header_row(raw: pd.DataFrame, look: int = 15) -> int:
    """First of the top rows with at least two text cells making up at least half of its
    non-empty cells (title lines above a table hold one cell); a position, not a value."""
    for i in range(min(look, len(raw))):
        r = raw.iloc[i].dropna()
        if len(r) >= 2 and r.map(lambda v: isinstance(v, str)).mean() >= 0.5:
            return i
    return 0


def excel_frames(path: Path) -> dict[str, tuple[int, pd.DataFrame]]:
    out = {}
    for n, raw in pd.read_excel(path, sheet_name=None, header=None, dtype=object).items():
        if raw.empty:                       # an empty sheet (some OEWS zips have one)
            out[n] = (0, raw)
            continue
        h = header_row(raw)
        d = raw.iloc[h + 1:].reset_index(drop=True)
        d.columns = [str(c).strip() if pd.notna(c) else f"col{j}"
                     for j, c in enumerate(raw.iloc[h])]
        out[n] = (h, d.dropna(how="all"))
    return out


def occ_code_column(df: pd.DataFrame) -> str | None:
    """The write-in sample's occupation code column: a code-like column whose name has 'occ'."""
    for c in df.columns:
        if "occ" in str(c).lower() and _is_code_col(str(c)) and codes(df[c]) is not None:
            return str(c)
    return None


def writeins_layout(path: Path) -> dict:
    """ACS write-in sample: the generic layout plus the count of write-ins per occupation code."""
    out = {"file": path.name, "kind": "acs_writeins", "sheets": {}}
    for n, (h, d) in excel_frames(path).items():
        s = {"header_row": h, **frame_layout(d)}
        oc = occ_code_column(d)
        if oc is not None:
            s["writeins_per_occ_code"] = {"column": oc, "counts": {
                str(k): int(v) for k, v in d[oc].dropna().astype(str).str.strip()
                .value_counts().sort_index().items()}}
        out["sheets"][n] = s
    return out


def excel_layout(path: Path) -> dict:
    return {"file": path.name, "sheets": {n: {"header_row": h, **frame_layout(d)}
                                          for n, (h, d) in excel_frames(path).items()}}


def _onet_member(z: zipfile.ZipFile, table: str) -> str | None:
    for n in z.namelist():
        if Path(n).name == f"{table}.txt":
            return n
    return None


def onet_read(z: zipfile.ZipFile, member: str, usecols=None) -> pd.DataFrame:
    with z.open(member) as fh:
        return pd.read_csv(fh, sep="\t", dtype=str, usecols=usecols, encoding_errors="replace",
                           quoting=csv.QUOTE_NONE)


def onet_layout(path: Path) -> dict:
    """One O*NET release: member names; for Task Statements and Emerging Tasks the columns, row
    count, missingness, Domain Source counts, Task Type / Category labels and the update dates
    per occupation. The Task column is never read."""
    out = {"file": path.name, "kind": "onet_release", "members": [], "tables": {}}
    with zipfile.ZipFile(path) as z:
        out["members"] = [Path(n).name for n in z.namelist() if not n.endswith("/")]
        for t in ONET_TABLES:
            m = _onet_member(z, t)
            if m is None:
                continue
            with z.open(m) as fh:
                cols = fh.readline().decode("utf-8", "replace").rstrip("\r\n").split("\t")
            keep = [c for c in cols if c.lower() not in ("task", "task statement")]
            d = onet_read(z, m, usecols=keep)
            r = {"columns": cols, "rows": len(d),
                 "missing": {c: int(d[c].isna().sum()) for c in keep}}
            if "Domain Source" in d:
                r["domain_source_counts"] = {str(k): int(v) for k, v in
                                             d["Domain Source"].fillna("<missing>")
                                             .value_counts().sort_index().items()}
            for lab in ("Task Type", "Category"):
                if lab in d:
                    r[f"{lab.lower().replace(' ', '_')}_labels"] = sorted(
                        d[lab].dropna().unique().tolist())
            if "Date" in d and "O*NET-SOC Code" in d:
                g = d.dropna(subset=["Date"]).groupby("O*NET-SOC Code")["Date"]
                r["update_dates_per_occupation"] = {k: sorted(set(v)) for k, v in g}
                r["n_occupations"] = int(d["O*NET-SOC Code"].nunique())
            out["tables"][t] = r
    return out


def qcew_quarters(paths: list[Path]):
    """Yield (quarter label 'YYYYqQ', US000 rows as str) from the API area files and from the
    annual quarterly single files (2010-2013; rows of area_fips US000 only, read in chunks)."""
    for p in sorted(paths):
        if p.suffix == ".zip":
            parts = []
            with zipfile.ZipFile(p) as z:
                m = next(n for n in z.namelist() if n.lower().endswith(".csv"))
                with z.open(m) as fh:
                    for ch in pd.read_csv(fh, dtype=str, chunksize=1_000_000):
                        parts.append(ch[ch.area_fips.str.strip() == "US000"])
            d = pd.concat(parts, ignore_index=True)
            for q, g in d.groupby("qtr"):
                yield f"{d.year.iloc[0]}q{q}", g
        else:
            yield p.stem.split("_")[-1], pd.read_csv(p, dtype=str)


def qcew_layout(paths: list[Path]) -> dict:
    """QCEW US000 quarters: columns of the first quarter; for each quarter the row count, the S5
    industry codes present by ownership code and the count of their suppressed rows."""
    out = {"kind": "qcew", "files": [p.name for p in sorted(paths)], "quarters": {}}
    for i, (lab, d) in enumerate(qcew_quarters(paths)):
        if i == 0:
            out["columns"] = list(d.columns)
        s = d[d.industry_code.isin(QCEW_S5)]
        sup = (s.disclosure_code.fillna("").str.strip() != "") if "disclosure_code" in s else None
        out["quarters"][lab] = {
            "rows": len(d),
            "s5_codes_by_own": {o: sorted(g.industry_code.unique()) for o, g in
                                s.groupby("own_code")},
            "s5_rows_suppressed": int(sup.sum()) if sup is not None else None}
    return out


def pums_layout(path: Path) -> dict:
    """ACS PUMS person zip: members, columns, row count and distinct OCCP codes (streamed)."""
    out = {"file": path.name, "kind": "acs_pums", "members": {}}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if not n.lower().endswith(".csv"):
                out["members"][n] = {"not_a_table": True}
                continue
            with z.open(n) as fh:
                cols = fh.readline().decode().strip().split(",")
            rows, occp = 0, set()
            with z.open(n) as fh:
                for ch in pd.read_csv(fh, usecols=["OCCP"], dtype=str, chunksize=500_000):
                    rows += len(ch)
                    occp |= set(ch.OCCP.dropna().str.strip())
            out["members"][n] = {"columns": cols, "rows": rows,
                                 "occp_codes": {"n_distinct": len(occp), "values": sorted(occp)}}
    return out


def pdf_text_pages(path: Path) -> int | None:
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:  # noqa: BLE001 - documentation only
        return None


def pums_dictionary_layout(path: Path) -> dict:
    """PUMS data dictionary (documentation): the variable names and the OCCP code values."""
    names, occp = [], []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            if row and row[0] == "NAME":
                names.append(row[1])
            elif len(row) > 4 and row[0] == "VAL" and row[1] == "OCCP":
                occp.append(row[4])
    return {"file": path.name, "kind": "pums_dictionary", "variables": names,
            "occp_codes": {"n_distinct": len(set(occp)), "values": sorted(set(occp))}}


def file_layout(path: Path) -> dict:
    path = Path(path)
    name, suf = path.name, path.suffix.lower()
    with open(path, "rb") as fh:
        head = fh.read(64).lstrip().lower()
    if head.startswith((b"<!doctype html", b"<html")):
        return {"file": name, "not_a_table": "HTML page (wrong URL; never read)"}
    if name.startswith("PUMS_Data_Dictionary"):
        return pums_dictionary_layout(path)
    if name.startswith("pub-io-write-ins"):
        return writeins_layout(path)
    if re.match(r"db_\d+_\d+_text\.zip", name):
        return onet_layout(path)
    if name.startswith("csv_pus"):
        return pums_layout(path)
    if suf in (".xlsx", ".xls"):
        return excel_layout(path)
    if re.match(r"oesm\d{2}(nat|in4)\.zip", name):
        return oews_zip_layout(path)
    if suf in (".csv", ".txt"):
        return {"file": name, **frame_layout(pd.read_csv(path, dtype=str,
                                                         encoding_errors="replace"))}
    if suf == ".pdf":
        return {"file": name, "kind": "documentation", "pages": pdf_text_pages(path)}
    raise ValueError(f"no reader for {name}")


P2_SOURCES = ("p2_acs_writeins", "p2_census_occ_index", "p2_census_occ_docs", "p2_onet_releases",
              "p2_acs_pums")


def pulls_of_record() -> dict[str, list[Path]]:
    out = {}
    for s in P2_SOURCES + ("p2_qcew_us",):
        try:
            out[s] = sorted(p for p in io.latest_pull(s).iterdir() if p.is_file())
        except FileNotFoundError:
            out[s] = []
    return out


def onet_domain_table(onet: list[dict]) -> pd.DataFrame:
    """Statement counts by Domain Source value and release (rows) for both tables (section 0.1)."""
    rows = []
    for r in onet:
        m = re.match(r"db_(\d+)_(\d+)_text", r["file"])
        if m is None:                       # the taxonomy crosswalk
            continue
        rel = m.groups()
        for t, tab in r["tables"].items():
            for k, v in tab.get("domain_source_counts", {}).items():
                rows.append({"release": f"{rel[0]}.{rel[1]}", "table": t, "domain_source": k,
                             "statements": v})
    if not rows:
        return pd.DataFrame(columns=["release", "table", "domain_source", "statements"])
    d = pd.DataFrame(rows)
    return d.pivot_table(index=["table", "release"], columns="domain_source", values="statements",
                         aggfunc="sum", fill_value=0)


def oews_zip_layout(path: Path) -> dict:
    """OEWS national or industry zip (p2_oews_manual): the generic Excel layout of each member
    (sheets, columns, header row, row and missingness counts, code lists); no value is read out."""
    import io as _io
    out = {"file": path.name, "kind": "oews", "members": {}}
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            if not m.lower().endswith((".xls", ".xlsx")):
                continue
            with z.open(m) as fh:
                buf = _io.BytesIO(fh.read())
            out["members"][m] = {n: {"header_row": h, **frame_layout(d)}
                                 for n, (h, d) in excel_frames(buf).items()}
    return out


OEWS_MANUAL = ("oesm07nat.zip", "oesm13nat.zip", "oesm19nat.zip", "oesm24nat.zip",
               "oesm25nat.zip", "oesm19in4.zip", "oesm25in4.zip", "oes_2019_hybrid_structure.xlsx",
               "soc_2000_to_2010_crosswalk.xls", "soc_2010_to_2018_crosswalk.xlsx")


def oews_run(out_dir: Path = OUT) -> dict:
    """Layout step for the OEWS manual files (section 0.1 step 2) and the H4 unit crosswalk
    (3.2) from the structure files and code lists: writes oews_layout.json, h4_units.csv,
    h4_units_placebo.csv and h4_units.json. Codes only; no employment or wage value is read."""
    from ailabor.analysis import p2_load as P
    out_dir.mkdir(parents=True, exist_ok=True)
    man = io.paths()["raw"] / "manual"
    rep = {f: file_layout(man / f) for f in OEWS_MANUAL}
    (out_dir / "oews_layout.json").write_text(json.dumps(rep, indent=1))
    summ = {}
    for lab, yrs in (("h4", (2013, 2019, 2025)), ("placebo", (2007, 2013, 2019))):
        r = P.h4_units(yrs)
        r["table"].to_csv(out_dir / ("h4_units.csv" if lab == "h4" else "h4_units_placebo.csv"),
                          index=False)
        summ[lab] = {k: v for k, v in r.items() if k != "table"}
        summ[lab]["years"] = list(yrs)
        summ[lab]["units_by_codes_in_last_year"] = {
            int(k): int(v) for k, v in r["table"][r["table"].year == yrs[-1]].groupby("unit")
            .size().value_counts().sort_index().items()}
        summ[lab]["not_in_all_years"] = {
            int(y): sorted(g.code) for y, g in r["table"][~r["table"].in_all_years].groupby("year")}
    (out_dir / "h4_units.json").write_text(json.dumps(summ, indent=1, default=str))
    return summ


def report(paths: list) -> list[dict]:
    return [file_layout(Path(p)) for p in paths]


def run_all(out_dir: Path = OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pulls = pulls_of_record()
    rep: dict = {}
    for s, files in pulls.items():
        if s == "p2_qcew_us":
            rep[s] = qcew_layout(files) if files else None
        else:
            rep[s] = [file_layout(p) for p in files]
    (out_dir / "layout.json").write_text(json.dumps(rep, indent=1, sort_keys=False))
    tab = onet_domain_table(rep.get("p2_onet_releases") or [])
    tab.to_csv(out_dir / "onet_domain_source_by_release.csv")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.files == ["oews"]:
        print(json.dumps(oews_run(a.out), indent=1, default=str)[:4000])
    elif a.files:
        print(json.dumps([file_layout(Path(p)) for p in a.files], indent=1))
    else:
        run_all(a.out)
        print(f"layout written to {a.out}")


if __name__ == "__main__":
    main()

