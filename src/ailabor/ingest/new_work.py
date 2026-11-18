"""Paper 2 raw inputs (preregistration/p2_new_work.md, section 3.1): every source in
config/sources.yaml tagged p2. Each file is pulled once into data/raw/<source>/<date>/ with its
sha256 in data/provenance.jsonl (section 0.1, step 2). Nothing here opens a file's contents.

- `urls` sources are fetched as listed (ACS write-ins, index editions, code lists and
  questionnaires, O*NET releases 20.1-31.0, ACS PUMS 2019 and 2024).
- p2_qcew_us: the QCEW open-data area file US000 for every quarter from 2014Q1 (the first year
  the open-data API serves) to the latest published one (the first quarter that answers 404
  ends the pull), and the annual quarterly single files for 2010-2013 (all areas; the loader
  keeps the US000 rows).
- p2_oews_manual: bls.gov refuses scripted downloads (HTTP 403), so the author saves these files
  by browser into data/raw/manual/; `record-manual` then logs their sha256 (no download).

Run: python -m ailabor.ingest.p2 [source ...] | record-manual
"""
from __future__ import annotations

import datetime as dt
import sys

import requests

from ailabor.ingest.p1 import fetch_urls
from ailabor.utils import io

QCEW_URL = "https://data.bls.gov/cew/data/api/{y}/{q}/area/US000.csv"
QCEW_SINGLE = "https://data.bls.gov/cew/data/files/{y}/csv/{y}_qtrly_singlefile.zip"
QCEW_FIRST, QCEW_API_FIRST = 2010, 2014


def fetch_qcew(name: str, last_year: int | None = None) -> list:
    files = []
    last_year = last_year or dt.date.today().year
    for y in range(QCEW_FIRST, QCEW_API_FIRST):
        files.append(io.fetch(name, QCEW_SINGLE.format(y=y), f"{y}_qtrly_singlefile.zip"))
    for y in range(QCEW_API_FIRST, last_year + 1):
        for q in (1, 2, 3, 4):
            try:
                files.append(io.fetch(name, QCEW_URL.format(y=y, q=q), f"US000_{y}q{q}.csv"))
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 404 and y >= last_year - 1:
                    return files    # first unpublished quarter
                raise
    return files


def record_manual(registry: dict) -> list:
    """Log the sha256 of each p2_oews_manual file the author saved to data/raw/manual/."""
    manual = io.paths()["raw"] / "manual"
    out = []
    for fname, url in registry["p2_oews_manual"]["manual"].items():
        p = manual / fname
        if p.exists():
            out.append(io.record_pull("p2_oews_manual", url, p, route="manual browser download"))
        else:
            print(f"missing (author to save by browser): {p}")
    return out


def main(names: list[str]) -> None:
    registry = {k: v for k, v in io.sources().items() if v.get("paper") == "p2"}
    if names == ["record-manual"]:
        print(f"recorded {len(record_manual(registry))} manual file(s)")
        return
    for name in names or registry:
        if name == "p2_qcew_us":
            files = fetch_qcew(name)
        elif "urls" in registry[name]:
            files = fetch_urls(name, registry[name])
        else:
            continue
        print(f"{name}: {len(files)} file(s) in {files[-1].parent}")


if __name__ == "__main__":
    main(sys.argv[1:])
