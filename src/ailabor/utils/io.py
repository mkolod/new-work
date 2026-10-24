"""Paths, Parquet IO, provenance stamps (git commit, input hashes).

Raw files are fetched once into data/raw/<source>/<YYYY-MM-DD>/ and never edited. Every fetch
appends a record (URL, time, bytes, sha256, HTTP validators) to data/provenance.jsonl, which is
committed, so each processed file can be traced to the exact raw bytes it came from.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml

ROOT = Path(__file__).resolve().parents[3]
PROVENANCE_LOG = ROOT / "data" / "provenance.jsonl"
USER_AGENT = "ailabor-research/0.1 (+https://github.com/mkolod/ai-labor-program)"
# Connect timeout short enough that a dead IPv6 route falls through to IPv4 quickly.
TIMEOUT = (10, 300)


def paths() -> dict[str, Path]:
    cfg = yaml.safe_load((ROOT / "config" / "paths.yaml").read_text())
    return {k: ROOT / v for k, v in cfg.items()}


def sources() -> dict[str, dict]:
    """Source registry (URL, licence, terms, redistribution) from config/sources.yaml."""
    return yaml.safe_load((ROOT / "config" / "sources.yaml").read_text())["sources"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return head + ("-dirty" if dirty.strip() else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def http_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def fetch(source: str, url: str, filename: str, *, date: str | None = None,
          raw_dir: Path | None = None, log: Path | None = None, session=None,
          headers: dict | None = None) -> Path:
    """Download url to <raw>/<source>/<date>/<filename> once; log provenance; return the path.

    An existing file for the same source, date and name is never overwritten: re-running on the
    same day reuses it, and a pull on a later day goes in a new dated directory.
    """
    date = date or dt.date.today().isoformat()
    raw_dir = raw_dir or paths()["raw"]
    log = log or PROVENANCE_LOG
    dest = raw_dir / source / date / filename
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    http = session or http_session()
    resp = http.get(url, headers=headers or {}, timeout=TIMEOUT, stream=True)
    resp.raise_for_status()
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as f:
        f.writelines(resp.iter_content(1 << 20))
    os.replace(tmp, dest)
    record_pull(source, url, dest, log=log, etag=resp.headers.get("ETag"),
                last_modified=resp.headers.get("Last-Modified"))
    return dest


def record_pull(source: str, url: str, path: Path, *, log: Path | None = None, **extra) -> dict:
    """Append one provenance record for a raw file obtained by any route (download, API extract)."""
    log = log or PROVENANCE_LOG
    record = {
        "source": source,
        "url": url,
        "file": _rel(path),
        "pulled": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        **extra,
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def latest_pull(source: str, raw_dir: Path | None = None) -> Path:
    """Most recent dated pull directory for a source."""
    base = (raw_dir or paths()["raw"]) / source
    dated = sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if not dated:
        raise FileNotFoundError(f"no pulls for {source}; run its ingest first")
    return dated[-1]


def write_parquet(df: pd.DataFrame, path: Path, inputs: list[Path]) -> Path:
    """Write df with provenance in the Parquet schema metadata: git commit and input hashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in df.columns[df.dtypes == object]:
        types = {type(v) for v in df[col].dropna()}
        if len(types) > 1:  # e.g. ids that are sometimes int, sometimes str: store as text
            df[col] = df[col].map(lambda v: v if pd.isna(v) else str(v), na_action="ignore")
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"ailabor_provenance"] = json.dumps({
        "git_commit": git_commit(),
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "inputs": {_rel(p): sha256_file(p) for p in inputs},
    }).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def read_provenance(path: Path) -> dict:
    meta = pq.read_schema(path).metadata or {}
    return json.loads(meta.get(b"ailabor_provenance", b"{}"))
