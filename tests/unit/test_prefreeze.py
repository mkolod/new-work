"""The paper before the freeze: the layout check prints only what section 0.1 step 2 allows, the
loaders refuse text before the tag, the Census crosswalk parsers, and the guarded runner's
refusals (section 0.1 step 7). Synthetic files only, so the tests run without data/raw; the
refusals run in a throwaway clone with the p2 tags deleted, so they still pass after the freeze."""
import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ailabor.analysis import analysis as A
from ailabor.analysis import layout as LY
from ailabor.analysis import load as LD
from ailabor.analysis import run as R
from ailabor.utils import io

SECRET_TITLES = ["Prompt whisperer", "Senior llm wrangler", "Chief vibes officer"]
SECRET_TASK = "Calibrate the flux capacitor for temporal displacement"


def _writein_xlsx(path: Path) -> Path:
    d = pd.DataFrame({"Obs#": [1, 2, 3, 4, 5],
                      "2018 PUMS OCC Code": ["1021", "1021", "0010", "4720", None],
                      "Occupation Write-in (OCW1)": SECRET_TITLES + ["Cashier", None],
                      "2017 PUMS IND Code": ["7380", "7380", "7870", "5390", "5390"]})
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame([["Public-Use Sample (synthetic)"], [None]]).to_excel(
            xw, sheet_name="PublicUse", header=False, index=False)
        d.to_excel(xw, sheet_name="PublicUse", startrow=3, index=False)
    return path


def _onet_zip(path: Path) -> Path:
    ts = pd.DataFrame({"O*NET-SOC Code": ["15-1252.00", "15-1252.00", "11-1011.00"],
                       "Task ID": [1, 2, 3], "Task": [SECRET_TASK, "Write code", "Lead"],
                       "Task Type": ["Core", "Supplemental", "Core"],
                       "Incumbents Responding": [10, 10, 5],
                       "Date": ["08/2026", "07/2019", "03/2024"],
                       "Domain Source": ["Incumbent", "Analyst - Transition", "Incumbent"]})
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("db_31_0_text/Task Statements.txt", ts.to_csv(sep="\t", index=False))
        z.writestr("db_31_0_text/Read Me.txt", "x")
    return path


def _dump(rep) -> str:
    return json.dumps(rep, default=str)


def test_writein_layout_counts_codes_and_never_prints_titles(tmp_path):
    p = _writein_xlsx(tmp_path / "pub-io-write-ins-acs2019.xlsx")
    rep = LY.file_layout(p)
    s = rep["sheets"]["PublicUse"]
    assert s["header_row"] == 3 and s["rows"] == 5
    assert s["writeins_per_occ_code"]["counts"] == {"0010": 1, "1021": 2, "4720": 1}
    assert s["missing"]["Occupation Write-in (OCW1)"] == 1
    assert "2018 PUMS OCC Code" in s["codes"]
    out = _dump(rep)
    for t in SECRET_TITLES + ["Cashier"]:
        assert t not in out


def test_code_test_rejects_text_columns():
    assert LY.codes(pd.Series(["0010", "1021", "15-1252"])) == ["0010", "1021", "15-1252"]
    assert LY.codes(pd.Series(["Cashier", "Waiter"])) is None        # no digit
    assert LY.codes(pd.Series(["0010", "web developer"])) is None    # a space
    f = LY.frame_layout(pd.DataFrame({"occ code": ["Cashier", "Clerk"], "x": [1, 2]}))
    assert f["skipped_code_columns"] == ["occ code"] and "Cashier" not in _dump(f)


def test_onet_layout_dates_and_domain_sources_without_task_text(tmp_path):
    rep = LY.file_layout(_onet_zip(tmp_path / "db_31_0_text.zip"))
    t = rep["tables"]["Task Statements"]
    assert t["domain_source_counts"] == {"Analyst - Transition": 1, "Incumbent": 2}
    assert t["update_dates_per_occupation"]["15-1252.00"] == ["07/2019", "08/2026"]
    assert t["task_type_labels"] == ["Core", "Supplemental"]
    assert SECRET_TASK not in _dump(rep) and "Write code" not in _dump(rep)
    tab = LY.onet_domain_table([rep])
    assert tab.loc[("Task Statements", "31.0"), "Incumbent"] == 2


def test_block_pairs_split_merge_and_one_to_one():
    d = pd.DataFrame({
        "a": ["0010", "0050", None, None, None, "4050", "4060", "4110"],
        "b": ["0010", None, "0051", "0052", "4055", None, None, "4110"],
        "sa": ["11-1011", "11-2020", None, None, None, "35-3021", "35-3022", "35-3031"],
        "sb": ["11-1011", None, "11-2021", "11-2022", "35-3023", None, None, "35-3031"]})
    p = LD._block_pairs(d, "a", "b", "sa", "sb")
    got = set(map(tuple, p.to_numpy()))
    assert got == {("0010", "0010"), ("0050", "0051"), ("0050", "0052"), ("4050", "4055"),
                   ("4060", "4055"), ("4110", "4110")}


def test_pad4():
    assert LD.pad4(pd.Series(["10", "100", "1000", "10.0", "15-1252"])).tolist() == [
        "0010", "0100", "1000", "0010", "15-1252"]


def _clone_without_tags(tmp_path, monkeypatch) -> Path:
    repo = tmp_path / "r"
    subprocess.run(["git", "clone", "-q", str(io.ROOT), str(repo)], check=True)
    tags = subprocess.run(["git", "-C", str(repo), "tag", "--list", "prereg-*"],
                          capture_output=True, text=True, check=True).stdout.split()
    for t in tags:
        subprocess.run(["git", "-C", str(repo), "tag", "-d", t], check=True, capture_output=True)
    for m in (io, R.io, LD.io):
        monkeypatch.setattr(m, "ROOT", Path(repo))
    return repo


def test_text_loaders_and_analysis_refused_before_freeze(tmp_path, monkeypatch):
    _clone_without_tags(tmp_path, monkeypatch)
    for f in (lambda: LD.writeins(2019), lambda: LD.index_edition("2016"),
              lambda: LD.onet_table("31.0", text=True)):
        with pytest.raises(PermissionError):
            f()
    with pytest.raises(PermissionError):
        A.run_all()


def test_runner_refuses_before_freeze(tmp_path, monkeypatch):
    _clone_without_tags(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="not frozen"):
        R.check_frozen()


def test_frozen_paths_cover_every_module_and_exist():
    mods = {str(p.relative_to(io.ROOT)) for p in (io.ROOT / "src" / "ailabor").rglob("p2_*.py")}
    mods.add("src/ailabor/ingest/new_work.py")
    assert mods <= set(R.FROZEN_PATHS)
    for p in R.FROZEN_PATHS:
        assert (io.ROOT / p).exists(), p


@pytest.mark.skipif(not (io.ROOT / "docs" / "decisions.md").exists(),
                    reason="needs the program-wide decision log docs/decisions.md, which is not published")
def test_runner_refuses_on_log_diff_config_hash_and_open_items(tmp_path, monkeypatch):
    src = io.ROOT
    repo = _clone_without_tags(tmp_path, monkeypatch)
    for p in R.FROZEN_PATHS + ["docs/decisions.md"]:
        dst = repo / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((src / p).read_bytes())
    doc = R.sha256_bytes((src / R.PREREG).read_bytes())
    dm = repo / "docs" / "decisions.md"
    dm.write_text(dm.read_text().replace(doc, "<sha256 removed in this test>"))
    g = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-q", "--allow-empty", "-m", "t"], check=True)
    subprocess.run(g + ["tag", "-a", A.TAG, "-m", "t"], check=True)
    with pytest.raises(SystemExit, match="not logged"):
        R.check_frozen()
    dm.write_text(dm.read_text() + f"\n{doc}\n")
    monkeypatch.setattr(A, "config_complete", lambda c=None: [])
    R.check_frozen()
    monkeypatch.setattr(A, "config_complete", lambda c=None: ["rater.models (4.4, Q8)"])
    with pytest.raises(SystemExit, match="open items"):
        R.check_frozen()
    monkeypatch.setattr(A, "config_complete", lambda c=None: [])
    f = repo / "src/ailabor/analysis/estimators.py"
    f.write_text(f.read_text() + "\n# edit\n")
    with pytest.raises(SystemExit, match="differs"):
        R.check_frozen()
    subprocess.run(["git", "-C", str(repo), "checkout", "--",
                    "src/ailabor/analysis/estimators.py"], check=True)
    cfgp = repo / R.CONFIG
    cfgp.write_text(cfgp.read_text() + "\n# edit\n")
    with pytest.raises(SystemExit, match="differs"):
        R.check_frozen()


def test_config_lists_open_items_until_decided():
    undecided = {**A.cfg(), "rater": {"models": []},
                 "title_matching": {"acss_threshold": None}}
    items = A.config_complete(undecided)
    assert any("rater.models" in i for i in items)
    assert any("acss_threshold" in i for i in items)
    done = {**A.cfg(), "pending": {}, "rater": {"models": ["m"]},
            "title_matching": {"acss_threshold": 50}}
    assert A.config_complete(done) == []


def test_raw_check_refuses_unlogged_bytes(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw" / "src_x" / "2026-11-05"
    raw.mkdir(parents=True)
    f = raw / "a.csv"
    f.write_text("x\n1\n")
    log = tmp_path / "data" / "provenance.jsonl"
    log.write_text(json.dumps({"file": "data/raw/src_x/2026-11-05/a.csv",
                               "sha256": io.sha256_file(f)}) + "\n")
    monkeypatch.setattr(io, "ROOT", tmp_path)
    monkeypatch.setattr(io, "PROVENANCE_LOG", log)
    monkeypatch.setattr(io, "paths", lambda: {"raw": tmp_path / "data" / "raw"})
    assert R.check_raw(("src_x",)) == 1
    f.write_text("x\n2\n")
    with pytest.raises(SystemExit, match="provenance"):
        R.check_raw(("src_x",))


def test_real_rep_columns_feed_summarize_part():
    """The real-layout replication returns the columns dryrun.summarize_part reads (run here
    on the stand-in layout, so no data file is needed)."""
    import numpy as np

    from ailabor.analysis import dryrun as D
    from ailabor.analysis import realdry as RD
    from ailabor.analysis import sim as sim
    lay = sim.h1_layout(2, "small", n_occ=120)
    sc = D.scenario("h1", "h1_small_phi1_b1+0D")
    rng, aux = np.random.default_rng(1), np.random.default_rng(2)
    rows = [{"scenario": sc["name"], "rep": i,
             **RD.real_rep(lay, sc, rng, aux, perms=19, n_random=30, draws=3)} for i in range(4)]
    r = D.summarize_part("h1", pd.DataFrame(rows))
    assert r["reps"] == 4 and "size_perm" in r["b1"] and "cover95_ri" in r["b3"]


def test_h4_units_components_and_prefix_links(monkeypatch):
    """Synthetic structure files: a 2010 code split into two 2018 codes forms one unit; an OES
    hybrid code kept by OEWS after 2019 joins its hybrid rows' codes; any other code absent from
    the structure files joins its broad group's codes."""
    from ailabor.analysis import load as P
    pairs = {"hybrid": pd.DataFrame({"h": ["15-1251", "15-1256", "11-1011"],
                                     "s18": ["15-1251", "15-1252", "11-1011"],
                                     "s10": ["15-1131", "15-1132", "11-1011"]}),
             "x1018": pd.DataFrame({"a": ["15-1131", "15-1132", "15-1132", "11-1011", "13-1021",
                                          "13-1022"],
                                    "b": ["15-1251", "15-1252", "15-1253", "11-1011", "13-1021",
                                          "13-1022"]}),
             "x0010": pd.DataFrame({"a": ["15-1021"], "b": ["15-1131"]})}
    pairs["hybrid"] = pd.concat([pairs["hybrid"], pd.DataFrame(
        {"h": ["15-1256", "13-1020"], "s18": ["15-1253", "13-1021"],
         "s10": ["15-1132", "13-1021"]})], ignore_index=True)
    codes = {2013: ["11-1011", "13-1021", "13-1022", "15-1131", "15-1132"],
             2019: ["11-1011", "13-1020", "15-1251", "15-1256"],
             2025: ["11-1011", "13-1020", "13-1029", "15-1251", "15-1252", "15-1253"]}
    monkeypatch.setattr(P, "_structure_pairs", lambda: pairs)
    monkeypatch.setattr(P, "oews_codes", lambda y: codes[y])
    r = P.h4_units((2013, 2019, 2025))
    t = r["table"].set_index(["year", "code"]).unit
    assert t[(2025, "15-1252")] == t[(2025, "15-1253")] == t[(2019, "15-1256")] \
        == t[(2013, "15-1132")]
    assert t[(2025, "15-1251")] == t[(2013, "15-1131")] != t[(2025, "15-1252")]
    assert r["linked_by_hybrid"] == {"2025:13-1020": ["13-1021"]}
    assert r["linked_by_prefix"] == {"2025:13-1029": ["13-1021", "13-1022"]}
    assert t[(2025, "13-1020")] == t[(2019, "13-1020")] == t[(2013, "13-1021")]
    assert t[(2025, "13-1029")] == t[(2013, "13-1022")] == t[(2013, "13-1021")]
    assert r["table"].in_all_years.all()


def test_raw_check_covers_manual_oews_files(tmp_path, monkeypatch):
    """The OEWS files the author saved by browser (data/raw/manual, source oews_manual) are
    checked against their provenance sha256 too (added 2026-11-07)."""
    man = tmp_path / "data" / "raw" / "manual"
    man.mkdir(parents=True)
    f = man / "oesm19in4.zip"
    f.write_bytes(b"zip")
    log = tmp_path / "data" / "provenance.jsonl"
    log.write_text(json.dumps({"source": "oews_manual", "file": "data/raw/manual/oesm19in4.zip",
                               "sha256": io.sha256_file(f)}) + "\n")
    monkeypatch.setattr(io, "ROOT", tmp_path)
    monkeypatch.setattr(io, "PROVENANCE_LOG", log)
    assert R.check_raw(()) == 1
    f.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="manual file"):
        R.check_raw(())
