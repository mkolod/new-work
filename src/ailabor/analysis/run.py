"""Paper 2: the guarded runner (preregistration/p2_new_work.md, section 0.1 step 7).

Refuses to start unless:
  1. the tag prereg-p2-v1 exists;
  2. the frozen paths (every Paper 2 module, the Paper 2 ingest, the shared builders it imports,
     utils/io.py, the config and the preregistration) have no diff against the tag;
  3. the sha256 of config/p2_prereg.yaml equals that of the config at the tag, and the sha256 of
     the preregistration document is logged in docs/decisions.md (the freeze entry);
  4. the config has no open item (p2_analysis.config_complete: ACSS threshold, rater models,
     the `pending` list);
  5. every raw file of record matches the sha256 logged at its pull (check_raw).
Any later change is a deviation: logged with date and reason, run on its own (--deviation k),
reported beside the frozen result, never instead of it.

Stages: --stage items builds the H2 items for the rater (and logs the AI-mention flag counts
before any rating); the rater runs separately on the Spark GPU after the author confirms it is
free (section 4.4); --stage all (default) writes papers/p2_new_work/analysis/findings.yaml and
findings_meta.json.

Run (in tmux, logs in logs/): taskset -c <cores> python -m ailabor.analysis.p2_run [--stage items]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time

import yaml

from ailabor.analysis import p2_analysis as a
from ailabor.utils import io

OUT = a.OUT
CONFIG = "config/p2_prereg.yaml"
PREREG = "preregistration/p2_new_work.md"
FROZEN_PATHS = ["src/ailabor/analysis/p2_analysis.py", "src/ailabor/analysis/p2_dryrun.py",
                "src/ailabor/analysis/p2_estimators.py", "src/ailabor/analysis/p2_layout.py",
                "src/ailabor/analysis/p2_load.py", "src/ailabor/analysis/p2_permdiag.py",
                "src/ailabor/analysis/p2_power9.py", "src/ailabor/analysis/p2_power_record.py",
                "src/ailabor/analysis/p2_realdry.py", "src/ailabor/analysis/p2_recheck.py",
                "src/ailabor/analysis/p2_run.py", "src/ailabor/analysis/p2_secondary.py",
                "src/ailabor/analysis/p2_sim.py", "src/ailabor/analysis/p2_text.py",
                "src/ailabor/analysis/p2_rater.py", "src/ailabor/analysis/p2_figures.py",
                "src/ailabor/analysis/p2_assembly_dry.py", "src/ailabor/analysis/p2_assembly.py",
                "src/ailabor/analysis/p2_calibration.py",
                "papers/p2_new_work/analysis/rater/prompts.yaml",
                "papers/p2_new_work/analysis/figures/make_figures.R",
                "src/ailabor/ingest/p2.py", "src/ailabor/ingest/p1.py",
                "src/ailabor/build/crosswalks.py", "src/ailabor/build/exposure.py",
                "src/ailabor/utils/io.py", "config/exposure.yaml", CONFIG, PREREG]
RAW_SOURCES = ("p2_acs_writeins", "p2_census_occ_index", "p2_census_occ_docs", "p2_onet_releases",
               "p2_qcew_us", "p2_acs_pums", "eloundou_gpts", "oews_2021_national",
               "occ_crosswalks", "fred_cpi", "onet_db", "felten_aioe", "bmr_sml", "webb_patents",
               "autor_dorn_tasks")
MANUAL_SOURCE = "p2_oews_manual"    # data/raw/manual files the author saved (bls.gov refuses scripts)
DEVIATIONS: dict = {   # k -> function(cfg) -> dict, added only with a logged deviation
    2: a.r11_may2024,
    3: lambda c: {**a.run_all(), "deviation": 3},   # whole analysis, corrected title matching
}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=io.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def has_tag(tag: str = a.TAG) -> bool:
    return git("tag", "--list", tag) == tag


def check_frozen() -> None:
    """Section 0.1 step 7: tag, frozen paths, config hash, logged document hash, no open item."""
    if not has_tag():
        raise SystemExit(f"not frozen: create the {a.TAG} tag first (preregistration section 0.1)")
    changed = git("diff", "--name-only", a.TAG, "--", *FROZEN_PATHS)
    if changed:
        # a logged deviation: the sha256 of the whole diff from the tag must appear in decisions.md
        dh = sha256_bytes(subprocess.run(["git", "diff", a.TAG, "--", *FROZEN_PATHS], cwd=io.ROOT,
                                         capture_output=True, check=True).stdout)
        if dh not in (io.ROOT / "docs" / "decisions.md").read_text():
            raise SystemExit(f"analysis code differs from {a.TAG}; log a deviation first "
                             f"(diff sha256 {dh}):\n{changed}")
    tagged = subprocess.run(["git", "show", f"{a.TAG}:{CONFIG}"], cwd=io.ROOT,
                            capture_output=True, check=True).stdout
    if sha256_bytes(tagged) != sha256_bytes((io.ROOT / CONFIG).read_bytes()):
        raise SystemExit("config hash differs from the tagged config")
    doc = sha256_bytes((io.ROOT / PREREG).read_bytes())
    if doc not in (io.ROOT / "docs" / "decisions.md").read_text():
        raise SystemExit(f"the preregistration sha256 {doc} is not logged in docs/decisions.md")
    open_items = a.config_complete()
    if open_items:
        raise SystemExit("config has open items; the freeze needs them decided:\n"
                         + "\n".join(open_items))


def check_raw(sources=RAW_SOURCES) -> int:
    """The raw files of record are the bytes logged at their pull: each file of each source's
    latest pull must have a provenance record with its sha256 (data/provenance.jsonl)."""
    logged = {}
    for line in io.PROVENANCE_LOG.read_text().splitlines():
        r = json.loads(line)
        logged.setdefault(r["file"], set()).add(r["sha256"])
    n = 0
    for s in sources:
        for f in sorted(p for p in io.latest_pull(s).iterdir() if p.is_file()):
            rel = str(f.relative_to(io.ROOT))
            if io.sha256_file(f) not in logged.get(rel, set()):
                raise SystemExit(f"raw file {rel} does not match its provenance record")
            n += 1
    for line in io.PROVENANCE_LOG.read_text().splitlines():     # the manual OEWS files
        r = json.loads(line)
        if r.get("source") == MANUAL_SOURCE:
            f = io.ROOT / r["file"]
            if not f.exists() or io.sha256_file(f) not in logged[r["file"]]:
                raise SystemExit(f"manual file {r['file']} is missing or differs from its record")
            n += 1
    return n


def meta() -> dict:
    return {"tag": a.TAG, "tag_commit": git("rev-list", "-n", "1", a.TAG),
            "head": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", *FROZEN_PATHS)),
            "config_sha256": sha256_bytes((io.ROOT / CONFIG).read_bytes()),
            "prereg_sha256": sha256_bytes((io.ROOT / PREREG).read_bytes()),
            "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def write(res: dict, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plain = json.loads(json.dumps(res, default=lambda x: x.item() if hasattr(x, "item")
                                  else str(x)))
    (OUT / name).write_text(yaml.safe_dump(plain, sort_keys=False, width=100))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["items", "all"], default="all")
    ap.add_argument("--deviation", type=int)
    args = ap.parse_args(argv)
    check_frozen()
    check_raw()
    if args.deviation is not None:
        if args.deviation not in DEVIATIONS:
            raise SystemExit(f"deviation {args.deviation} is not logged")
        write(DEVIATIONS[args.deviation](a.cfg()), f"findings_deviation{args.deviation}.yaml")
        return
    if args.stage == "items":
        r = a.h2_items()
        print(json.dumps(r["flags"], indent=1))
        return
    res = a.run_all()
    write(res, "findings.yaml")
    (OUT / "findings_meta.json").write_text(json.dumps(meta(), indent=1))


if __name__ == "__main__":
    main()
