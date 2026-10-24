"""Analysis panels written to data/processed as Parquet (occupation-year, industry-year, DWS person-level).

dws target: one row per person in the January 2018-2026 supplements who reports losing or leaving a
job in the three prior calendar years (DWREAS 1-6). No further sample restrictions: displacement
status (DWSTAT), reason, age and the treatment of the 2022 wave are analysis choices fixed in the
preregistration, not here. The build reports counts and code coverage only, never outcomes.

Derived columns:
- loss_year = YEAR - DWLASTWRK for DWLASTWRK 1-3 (so a 2023 loss in the 2024 wave is 2023).
- lost_occ2010: DWOCC mapped with the OCC -> OCC2010 pairs IPUMS assigns in the same wave
  (DWOCC uses the survey year's Census scheme, like OCC); in the 2018 wave a DWOCC code not seen
  as a current OCC is kept if it is itself a valid OCC2010 code. 9990 (unknown) stays missing.
- IPUMS special codes -> missing, and *_topcoded flags, per config/dws_coding.yaml.
- exp_*: exposure of the lost occupation from data/interim/p3/exposure_occ2010.parquet.

Run: python -m ailabor.build.panels --target dws
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd
import yaml

from ailabor.utils import io

DWS_SOURCE = "ipums_cps_dws"


def read_dws(columns: list[str] | None = None) -> tuple[pd.DataFrame, list]:
    """Latest IPUMS DWS extract as a DataFrame (numeric codes), plus its input files."""
    from ipumspy import readers

    d = io.latest_pull(DWS_SOURCE)
    ddi_path, dat_path = next(d.glob("*.xml")), next(d.glob("*.dat.gz"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # CitationWarning: the citation is in docs/data_sources.md
        ddi = readers.read_ipums_ddi(ddi_path)
        df = readers.read_microdata(ddi, dat_path, subset=columns)
    return df, [ddi_path, dat_path]


def coding() -> dict:
    return yaml.safe_load((io.ROOT / "config" / "dws_coding.yaml").read_text())


# --- pure transformations (unit-tested) ----------------------------------------------------------

def clean_dws(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Special codes -> missing, unavailable wave-variables -> missing, top-code flags, loss year."""
    df = df.copy()
    for var, cut in cfg["special_from"].items():
        if var in df:
            df[var] = df[var].astype("Float64").mask(df[var] >= cut)
    for var, years in cfg.get("unavailable", {}).items():
        if var in df:
            df[var] = df[var].mask(df.YEAR.isin(years))
    for var, by_year in cfg["topcodes"].items():
        if var in df:
            cut = df.YEAR.map(by_year).astype("Float64")
            df[f"{var}_topcoded"] = (df[var] >= cut - 1e-6).astype("boolean").mask(
                df[var].isna() | cut.isna())
    ok = df.DWLASTWRK.isin(cfg["loss_year_codes"])
    df["loss_year"] = (df.YEAR - df.DWLASTWRK).where(ok).astype("Int64")
    return df


def lost_occ2010(df: pd.DataFrame, occ_map: pd.DataFrame) -> pd.DataFrame:
    """Add lost_occ2010 and lost_occ2010_source (same-wave IPUMS pair, identity, or missing)."""
    m = occ_map.rename(columns={"year": "YEAR", "occ": "DWOCC", "occ2010": "lost_occ2010"})
    out = df.merge(m, on=["YEAR", "DWOCC"], how="left", validate="many_to_one")
    out["lost_occ2010_source"] = out.lost_occ2010.notna().map({True: "same_wave_occ", False: None})
    valid = set(occ_map.occ2010)
    ident = (out.lost_occ2010.isna() & (out.YEAR == 2018) & out.DWOCC.isin(valid)
             & (out.DWOCC != 9990))
    out.loc[ident, "lost_occ2010"] = out.loc[ident, "DWOCC"]
    out.loc[ident, "lost_occ2010_source"] = "identity_2010_scheme"
    out["lost_occ2010"] = out.lost_occ2010.astype("Int64")
    return out


def build_dws() -> None:
    cfg = coding()
    df, inputs = read_dws()
    df = df[df.DWREAS.between(1, 6)]
    df = clean_dws(df, cfg)
    occ_map = pd.read_parquet(io.paths()["interim"] / "p3" / "cps_occ_to_occ2010.parquet")
    df = lost_occ2010(df, occ_map)
    exp_path = io.paths()["interim"] / "p3" / "exposure_occ2010.parquet"
    exp = pd.read_parquet(exp_path)
    exp = exp.rename(columns={c: f"exp_{c}" for c in exp.columns if c != "occ2010"})
    df = df.merge(exp, left_on="lost_occ2010", right_on="occ2010", how="left").drop(
        columns="occ2010")
    out = io.paths()["processed"] / "p3" / "dws_person.parquet"
    io.write_parquet(df, out, inputs + [exp_path,
                                        io.paths()["interim"] / "p3" / "cps_occ_to_occ2010.parquet"])
    # Counts and coverage only.
    cov = df.groupby("YEAR").agg(rows=("DWREAS", "size"), displaced=("DWSTAT", lambda s: (s == 1).sum()),
                                 loss_year_known=("loss_year", "count"),
                                 lost_occ2010=("lost_occ2010", "count"),
                                 aioe=("exp_aioe", "count"), eloundou=("exp_eloundou_human_beta", "count"))
    print(cov.to_string())
    print(f"lost_occ2010 sources: {df.lost_occ2010_source.value_counts(dropna=False).to_dict()}")
    print(f"wrote {out} ({len(df):,} rows, {df.shape[1]} columns)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["dws"], required=True)
    args = ap.parse_args()
    {"dws": build_dws}[args.target]()


if __name__ == "__main__":
    main()
