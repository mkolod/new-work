"""Occupation crosswalks to IPUMS OCC2010: SOC 2010/2018 -> Census 2010/2018 codes -> OCC2010.

Rules (docs/econometrics_standards.md, classification breaks):
- A detailed SOC code goes to the Census code whose SOC pattern matches it most specifically. Census
  patterns mix detailed codes (11-1011), broad groups (13-1020: last digit free) and residual groups
  with X wildcards (13-20XX). SOC detailed codes never end in 0, so a trailing 0 marks a group.
- Census 2010 codes go to OCC2010 through the IPUMS 2010->2012 collapse; Census 2018 codes through
  the IPUMS 2018->2010 crosswalk. Both are checked against the OCC -> OCC2010 pairs IPUMS itself
  assigns in the extract (cps_occ_to_occ2010), which are also used directly for the lost job's DWOCC.

Outputs in data/interim/p3/. Run: python -m ailabor.build.crosswalks
"""
from __future__ import annotations

import re

import pandas as pd

from ailabor.utils import io

# --- pure functions (unit-tested) ----------------------------------------------------------------

def soc_pattern(code: str) -> tuple[re.Pattern, int] | None:
    """Regex and specificity (number of fixed digits) for a Census SOC pattern, or None if unusable."""
    code = str(code).strip().upper()
    if not re.fullmatch(r"\d\d-[\dX]{4}", code):
        return None
    head, tail = code[:3], code[3:]
    if "X" not in tail:
        stripped = tail.rstrip("0")
        tail = stripped + "X" * (4 - len(stripped))
    fixed = 2 + sum(c != "X" for c in tail)
    return re.compile(re.escape(head) + tail.replace("X", r"\d")), fixed


def match_soc(socs, patterns: pd.DataFrame) -> pd.DataFrame:
    """Map each detailed SOC code to the Census code with the most specific matching pattern.

    patterns: columns census, soc (pattern). Returns soc, census, specificity; unmatched SOC codes
    are dropped. Raises if two Census codes match a SOC code with equal specificity.
    """
    compiled = [(r.census, *p) for r in patterns.itertuples() if (p := soc_pattern(r.soc))]
    rows = []
    for soc in pd.unique(pd.Series(socs).dropna()):
        hits = [(fixed, census) for census, rx, fixed in compiled if rx.fullmatch(soc)]
        if not hits:
            continue
        best = max(f for f, _ in hits)
        top = sorted({c for f, c in hits if f == best})
        if len(top) > 1:
            raise ValueError(f"SOC {soc} matches Census codes {top} equally")
        rows.append((soc, top[0], best))
    return pd.DataFrame(rows, columns=["soc", "census", "specificity"])


def parse_collapse(raw: pd.DataFrame) -> pd.DataFrame:
    """IPUMS '2010 codes collapsed in 2012' sheet -> census2010, census2012 pairs."""
    rows, current = [], None
    for c2012, c2010 in zip(raw[0], raw[2], strict=True):
        if isinstance(c2012, str) and re.fullmatch(r"\d{4}", c2012.strip()):
            current = c2012.strip()
        elif isinstance(c2010, str) and re.fullmatch(r"\d{4}", c2010.strip()) and current:
            rows.append((c2010.strip(), current))
    return pd.DataFrame(rows, columns=["census2010", "census2012"])


# --- builders ------------------------------------------------------------------------------------

def census2018_patterns(xlsx) -> pd.DataFrame:
    a = pd.read_excel(xlsx, sheet_name="2018 Census Occ Code List", header=None, dtype=str)
    a = a.iloc[:, 1:4].set_axis(["title", "census", "soc"], axis=1)
    a = a[a.census.fillna("").str.strip().str.fullmatch(r"\d{4}")]
    return a.assign(census=a.census.str.strip(), soc=a.soc.str.strip())[["census", "soc", "title"]]


def census2010_patterns(xlsx) -> pd.DataFrame:
    b = pd.read_excel(xlsx, sheet_name="2010 to 2018 Crosswalk ", header=None, dtype=str,
                      skiprows=4).iloc[:, :3].set_axis(["soc", "census", "title"], axis=1)
    b = b[b.census.fillna("").str.strip().str.fullmatch(r"\d{4}") & b.soc.notna()]
    b = b.assign(census=b.census.str.strip(), soc=b.soc.str.strip())
    return b.drop_duplicates(["census", "soc"])[["census", "soc", "title"]]


def ipums_2018_to_occ2010(xlsx) -> pd.DataFrame:
    x = pd.read_excel(xlsx, dtype=str).iloc[:, [0, 2]].set_axis(["occ2010", "census2018"], axis=1)
    x = x[x.census2018.str.fullmatch(r"\d{4}") & x.occ2010.str.fullmatch(r"\d{4}")]
    return x[x.census2018 != "0000"].drop_duplicates()


def cps_occ_to_occ2010(dws: pd.DataFrame) -> pd.DataFrame:
    """OCC -> OCC2010 pairs as IPUMS assigns them in each wave (current job, OCC > 0)."""
    m = (dws.loc[dws.OCC > 0, ["YEAR", "OCC", "OCC2010"]].drop_duplicates()
         .rename(columns=str.lower))
    if m.duplicated(["year", "occ"]).any():
        raise ValueError("OCC maps to more than one OCC2010 within a wave")
    return m.reset_index(drop=True)


def main() -> None:
    from ailabor.build.panels import read_dws  # local import: panels imports this module

    out = io.paths()["interim"] / "p3"
    xw = io.latest_pull("occ_crosswalks")
    census_xlsx = xw / "census_2018_occ_codes_and_crosswalk.xlsx"
    dws, dws_inputs = read_dws(["YEAR", "OCC", "OCC2010"])

    p18, p10 = census2018_patterns(census_xlsx), census2010_patterns(census_xlsx)
    collapse = parse_collapse(pd.read_excel(xw / "ipums_2010-collapsed-in-2012.xlsx", header=None,
                                            dtype=str))
    x18 = ipums_2018_to_occ2010(xw / "ipums_cps_2020-on-occ2010-xwalk.xlsx")
    emp = cps_occ_to_occ2010(dws)

    # Census 2010 -> OCC2010: collapse where IPUMS combined codes in 2012, identity otherwise.
    c10 = p10[["census"]].drop_duplicates().rename(columns={"census": "census2010"})
    c10 = c10.merge(collapse, on="census2010", how="left")
    c10["occ2010"] = c10.census2012.fillna(c10.census2010).astype(int)
    # Census 2018 -> OCC2010 from the IPUMS crosswalk.
    c18 = x18.assign(occ2010=x18.occ2010.astype(int))[["census2018", "occ2010"]]

    # Validation against IPUMS's own assignment in the extract.
    seen = set(emp.occ2010)
    e18 = emp[emp.year >= 2020].assign(census2018=lambda d: d.occ.map("{:04d}".format))
    chk = e18.merge(c18, on="census2018", how="left", suffixes=("_ipums", "_xwalk"))
    disagree = chk[chk.occ2010_xwalk.notna() & (chk.occ2010_ipums != chk.occ2010_xwalk)]
    print(f"census2018->occ2010: {len(c18)} codes; disagreements with extract: "
          f"{disagree[['census2018', 'occ2010_ipums', 'occ2010_xwalk']].drop_duplicates().values.tolist()}")
    print(f"census2010->occ2010: {len(c10)} codes; not seen as OCC2010 in extract: "
          f"{sorted(set(c10.occ2010) - seen)}")

    inputs = [census_xlsx, xw / "ipums_2010-collapsed-in-2012.xlsx",
              xw / "ipums_cps_2020-on-occ2010-xwalk.xlsx"]
    io.write_parquet(p18, out / "census2018_soc_patterns.parquet", [census_xlsx])
    io.write_parquet(p10, out / "census2010_soc_patterns.parquet", [census_xlsx])
    io.write_parquet(c10, out / "census2010_to_occ2010.parquet", inputs)
    io.write_parquet(c18, out / "census2018_to_occ2010.parquet", inputs)
    io.write_parquet(emp, out / "cps_occ_to_occ2010.parquet", dws_inputs)
    print(f"wrote crosswalks to {out}")


if __name__ == "__main__":
    main()
