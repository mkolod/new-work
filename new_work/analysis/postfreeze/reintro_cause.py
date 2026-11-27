"""Paper 2, V9-2 (docs/decisions.md, 2026-11-16): why 29 of the 30 same-occupation matched statements were last present
in release 28.3. Diagnostic of the source and its processing: per-reintroduction presence by release, Task IDs, the
occupation's statement counts and update dates, whether the matched text moved to another occupation, type/source/date
of both statements, an exact-equality flag; global parse checks for releases 28.3-31.0 and the statement transition
counts for every adjacent pair of releases from 25.1 to 31.0. Writes reintro_cause.json and reintro_ledger.csv
(O*NET Task IDs and flags, no text). Prints aggregates only.

Usage (from the repository root): PYTHONPATH=src taskset -c 5 python papers/p2_new_work/analysis/postfreeze/reintro_cause.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
from rapidfuzz.utils import default_process

from ailabor.analysis import p2_layout as L
from ailabor.analysis import p2_load as P

HERE = Path(__file__).resolve().parent


def rk(r) -> tuple:
    return tuple(int(x) for x in str(r).split("."))


def main() -> None:
    rel = dict(P.onet_statements())
    order = sorted(rel, key=rk)
    nd = pd.read_csv(HERE / "h2_novelty_dated.csv", comment="#", dtype=str)
    led = pd.read_csv(HERE / "h2_task_ledger.csv", comment="#", dtype=str)
    newinfo = led[led.is_new == "1"].set_index("task_id")
    out: dict = {"label": "post-freeze V9-2 (docs/decisions.md 2026-11-16), diagnostic"}
    rows = []
    for r in nd[nd.same_class == "near-duplicate"].itertuples():
        ni = newinfo.loc[r.task_id]
        pr, up = ni.prev_release, ni.release
        span = [k for k in order if rk("25.1") <= rk(k) <= rk(up)]
        pres = {}
        for k in span:
            d = rel[k]
            pres[k] = bool(((d.occ == r.occ) & (d.text == r.same_match_text)).any())
        last = max((k for k in span if rk(k) <= rk(pr) and pres[k]), key=rk)
        m = rel[last][(rel[last].occ == r.occ) & (rel[last].text == r.same_match_text)].iloc[0]
        nw = rel[up][(rel[up].occ == r.occ) & (rel[up].task_id.astype(str) == str(r.task_id))].iloc[0]
        moved = [k for k in order if rk("29.0") <= rk(k) <= rk(pr)
                 and ((rel[k].text == r.same_match_text) & (rel[k].occ != r.occ)).any()]
        cnt = {k: int((rel[k].occ == r.occ).sum()) for k in order if rk(last) <= rk(k) <= rk(up)}
        dates = {k: sorted(set(rel[k][rel[k].occ == r.occ].date.astype(str))) for k in order if rk(last) <= rk(k) <= rk(up)}
        rows.append({
            "task_id_new": str(r.task_id), "task_id_matched": str(m.task_id), "same_task_id": str(m.task_id) == str(r.task_id),
            "occ": r.occ, "release": up, "prev_release": pr, "match_last_release": last,
            "present_by_release": "".join("1" if pres[k] else "0" for k in span), "releases_span": f"{span[0]}-{span[-1]}",
            "absent_releases_between": ",".join(k for k in span if rk(last) < rk(k) <= rk(pr) and not pres[k]),
            "occ_counts": json.dumps(cnt), "occ_dates": json.dumps(dates),
            "matched_text_in_other_occ_29_0_to_prev": ",".join(moved),
            "type_new": nw.task_type, "type_matched": m.task_type, "source_new": nw.domain_source,
            "source_matched": m.domain_source, "date_new": str(nw.date), "date_matched": str(m.date),
            "exact_equal_default_process": default_process(str(r.text)) == default_process(str(r.same_match_text)),
            "tsr": float(r.same_tsr)})
    rl = pd.DataFrame(rows)
    rl.to_csv(HERE / "reintro_ledger.csv", index=False)
    out["per_reintroduction"] = {
        "n": int(len(rl)), "same_task_id": int(rl.same_task_id.sum()),
        "match_last_release": rl.match_last_release.value_counts().to_dict(),
        "exact_equal_default_process": int(rl.exact_equal_default_process.sum()),
        "type_changed": int((rl.type_new != rl.type_matched).sum()),
        "source_changed": int((rl.source_new != rl.source_matched).sum()),
        "moved_to_other_occupation": int((rl.matched_text_in_other_occ_29_0_to_prev != "").sum()),
        "occupations": int(rl.occ.nunique()),
        "absent_release_patterns": rl.absent_releases_between.value_counts().to_dict()}
    # ---- parse checks ------------------------------------------------------------------------------------------------
    pc = {}
    for k in [x for x in order if rk("28.3") <= rk(x) <= rk("31.0")]:
        with zipfile.ZipFile(P._onet_zip(k)) as z:
            mname = L._onet_member(z, "Task Statements")
            raw = z.read(mname)
        lines = raw.decode("utf-8", "replace").splitlines()
        nonblank = [x for x in lines[1:] if x.strip()]
        pc[k] = {"member": mname, "raw_rows": len(nonblank), "parsed_rows": int(len(rel[k])),
                 "replacement_chars": raw.decode("utf-8", "replace").count("�"),
                 "occupations": int(rel[k].occ.nunique()), "header": lines[0].split("\t")}
    out["parse_checks"] = pc
    # ---- transitions between adjacent releases -------------------------------------------------------------------------
    span = [k for k in order if rk("25.1") <= rk(k) <= rk("31.0")]
    sets = {k: set(zip(rel[k].occ, rel[k].text)) for k in span}
    dsets = {k: rel[k].groupby("occ").date.agg(lambda s: tuple(sorted(set(s.astype(str))))).to_dict() for k in span}
    trans = []
    for a, b in zip(span[:-1], span[1:]):
        gone = sets[a] - sets[b]
        occ_b = set(rel[b].occ)
        gone_occ_kept = {x for x in gone if x[0] in occ_b}
        changed = {o for o in dsets[a] if o in dsets[b] and dsets[a][o] != dsets[b][o]}
        g_changed = {x for x in gone_occ_kept if x[0] in changed}
        later = set().union(*[sets[k] for k in span if rk(k) > rk(b)]) if b != span[-1] else set()
        trans.append({"from": a, "to": b, "statements_from": len(sets[a]), "dropped": len(gone),
                      "dropped_occupation_still_present": len(gone_occ_kept),
                      "dropped_in_occupations_with_changed_dates": len(g_changed),
                      "dropped_in_occupations_with_unchanged_dates": len(gone_occ_kept - g_changed),
                      "dropped_that_return_later_same_occupation": len(gone & later),
                      "occupations_dates_changed": len(changed),
                      "occupations_dropping_statements": len({x[0] for x in gone_occ_kept})})
    out["transitions"] = trans
    # the 28.3 -> 29.0 drops, in more detail
    a, b = "28.3", "29.0"
    gone = sets[a] - sets[b]
    occ_gone = pd.Series([x[0] for x in gone]).value_counts()
    out["drop_28_3_to_29_0"] = {"occupations": int(occ_gone.size), "statements": int(len(gone)),
                                "statements_per_occupation_median": float(occ_gone.median()) if len(occ_gone) else 0.0,
                                "reintroduction_occupations_among_them": int(len(set(rl.occ) & set(occ_gone.index)))}
    # did the occupations of the reintroductions lose ALL their 28.3 statements in 29.0?
    lost = []
    for o in sorted(set(rl.occ)):
        s28 = {x for x in sets["28.3"] if x[0] == o}
        s29 = {x for x in sets["29.0"] if x[0] == o}
        lost.append({"occ": o, "n_28_3": len(s28), "n_29_0": len(s29), "kept": len(s28 & s29)})
    out["reintroduction_occupations_28_3_vs_29_0"] = lost
    (HERE / "reintro_cause.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "parse_checks"}, indent=1, default=str))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "header"} for k, v in pc.items()}, indent=1))


if __name__ == "__main__":
    main()
