"""Paper 2, post-freeze item P5 (docs/decisions.md, 2026-11-11): the task result made auditable.
Descriptive, from the stored items (data/interim/p2/*_items_key.parquet, updates.parquet), the stored
ratings and the O*NET releases. Writes (beside this file):
  h2_task_ledger.csv   items with O*NET text (CC BY 4.0, attributed in the header), pairing, novelty
                       score, the nearest statement of the previous release, rater labels and flags
  h2_occupations.csv   the 33 occupations: new tasks, comparators, mean scores and the gap
  h2_audit.json        sample flow, threshold counts, weighting check, examples, confusion matrices,
                       the author's blind-check chronology
Prints counts and summary numbers only.

Usage (from the repository root): python papers/p2_new_work/analysis/postfreeze/h2_audit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process

from ailabor.analysis import p2_analysis as A
from ailabor.analysis import p2_load as P
from ailabor.analysis import p2_secondary as sec

HERE = Path(__file__).resolve().parent
INT = Path("data/interim/p2")
SCORE = {"E0": 0.0, "E1": 1.0, "E2": 0.5, "E3": 0.5}


def modal(row) -> str | None:
    labs = [row[f"label_{i}"] for i in range(3) if isinstance(row[f"label_{i}"], str) and row[f"label_{i}"]]
    labs = ["E2" if x == "E3" else x for x in labs]
    if not labs:
        return None
    vc = pd.Series(labs).value_counts()
    top = vc[vc == vc.max()].index.tolist()
    return top[0] if len(top) == 1 else labs[0]


def confusion(human: pd.Series, rater: pd.Series) -> dict:
    h = human.map(lambda x: "E2" if x == "E3" else x)
    r = rater.map(lambda x: "E2" if x == "E3" else x)
    tab = pd.crosstab(h, r).reindex(index=["E0", "E1", "E2"], columns=["E0", "E1", "E2"], fill_value=0)
    return {"rows_human_cols_rater": tab.to_dict(orient="index"), "n": int(tab.values.sum())}


def main() -> None:
    c = A.cfg()
    out: dict = {"label": "post-freeze P5 (docs/decisions.md 2026-11-11); descriptive"}
    # ---- sample flow (metadata) ----------------------------------------------------------------
    ups = pd.read_parquet(INT / "updates.parquet")
    val, h2occ = sec.validation_half(sorted(P.onet_table(c["task_diff"]["last_release"]).occ.unique()),
                                     c["rater"]["validation_seed"])
    h2occ = set(h2occ)
    post = ups[ups.window == "post"]
    flow = {
        "statements_in_update_events_all_windows": int(len(ups)),
        "statements_in_post_window_updates": int(len(post)),
        "post_in_h2_half": int(post.occ.isin(h2occ).sum()),
        "post_h2_new_by_similarity": int((post.occ.isin(h2occ) & post.new).sum()),
        "post_h2_new_incumbent": int((post.occ.isin(h2occ) & post.new & post.incumbent).sum()),
        "post_h2_new_non_incumbent_by_source": post[post.occ.isin(h2occ) & post.new & ~post.incumbent]
        .domain_source.value_counts().to_dict(),
        "occupations_post_h2_updates": int(post[post.occ.isin(h2occ)].occ.nunique()),
    }
    thr = {}
    base = post[post.occ.isin(h2occ) & post.incumbent]
    for t in (70, 75, 80, 85, 90):
        thr[str(t)] = int((base.max_sim < t).sum())
    flow["new_incumbent_h2_by_threshold"] = thr
    out["flow"] = flow
    # ---- ledger ----------------------------------------------------------------------------------
    key = pd.read_parquet(INT / "h2_items_key.parquet")
    rel = dict(P.onet_statements())
    titles = A._onet_titles()

    def text_of(release, tid):
        d = rel[str(release)] if str(release) in rel else rel[f"{float(release):.1f}"]
        m = d[d.task_id.astype(str) == str(tid)]
        return m.text.iloc[0] if len(m) else None

    key["src_release"] = np.where(key.is_new == 1, key.release, key.prev_release)
    key["text"] = [text_of(r, t) for r, t in zip(key.src_release, key.task_id)]
    near_txt, near_sim = [], []
    for _, r in key.iterrows():
        if r.is_new != 1:
            near_txt.append(None); near_sim.append(np.nan); continue
        d = rel[str(r.prev_release)] if str(r.prev_release) in rel else rel[f"{float(r.prev_release):.1f}"]
        pool = d[d.occ == r.occ].text.tolist()
        m = process.extractOne(r.text, pool, scorer=fuzz.token_set_ratio, processor=default_process)
        near_txt.append(m[0] if m else None); near_sim.append(m[1] if m else np.nan)
    key["nearest_previous_statement"] = near_txt
    key["nearest_similarity"] = near_sim
    prim = pd.read_parquet(INT / "ratings/h2_exposure_primary.parquet").rename(
        columns={"label": "label_primary", "score": "score_primary"})
    chk = pd.read_parquet(INT / "ratings/h2_exposure_check.parquet").rename(
        columns={"label": "label_check", "score": "score_check"})
    why = pd.read_parquet(INT / "ratings/h2_why_human_primary.parquet")[["item", "label"]].rename(
        columns={"label": "why_human_primary"})
    led = key.merge(prim, on="item").merge(chk, on="item").merge(why, on="item")
    led["occ_title"] = led.occ.map(titles)
    cols = ["item", "occ", "occ_title", "is_new", "task_id", "pair_id", "release", "prev_release",
            "date", "domain_source", "task_type", "max_sim", "ai_flag", "text",
            "nearest_previous_statement", "nearest_similarity", "label_primary", "score_primary",
            "label_check", "score_check", "why_human_primary"]
    led = led[cols].sort_values(["occ", "is_new", "task_id"], ascending=[True, False, True])
    hdr = ("# Paper 2 task ledger (post-freeze P5, docs/decisions.md 2026-11-11). Task text from the O*NET "
           "database (releases 27.3-31.0), National Center for O*NET Development, licensed CC BY 4.0 "
           "(https://www.onetcenter.org/license_db.html); used and modified (columns added). Labels: the "
           "rater's modal label (E3 folded into E2; scores E0 = 0, E1 = 1, E2 = 0.5).\n")
    with open(HERE / "h2_task_ledger.csv", "w") as f:
        f.write(hdr)
        led.to_csv(f, index=False)
    # ---- structure: duplicates, repeat updates, comparator reuse ----------------------------------
    new, comp = led[led.is_new == 1], led[led.is_new == 0]
    out["structure"] = {
        "new_tasks": int(len(new)), "comparators": int(len(comp)), "occupations": int(new.occ.nunique()),
        "new_task_ids_unique": int(new.task_id.nunique()),
        "occupations_with_more_than_one_update": int(new.groupby("occ").release.nunique().gt(1).sum()),
        "comparator_rows_reusing_a_task_id_within_occupation": int(comp.duplicated(["occ", "task_id"]).sum()),
        "new_by_task_type": new.task_type.value_counts(dropna=False).to_dict(),
        "comp_by_task_type": comp.task_type.value_counts(dropna=False).to_dict(),
        "new_by_release": new.release.astype(str).value_counts().to_dict()}
    # ---- occupations and the weighting identity ------------------------------------------------
    g = led.groupby(["occ", "occ_title"]).apply(lambda d: pd.Series({
        "new_tasks": int((d.is_new == 1).sum()), "comparators": int((d.is_new == 0).sum()),
        "mean_new": d.loc[d.is_new == 1, "score_primary"].mean(),
        "mean_comp": d.loc[d.is_new == 0, "score_primary"].mean()}), include_groups=False).reset_index()
    g["gap"] = g.mean_new - g.mean_comp
    g.to_csv(HERE / "h2_occupations.csv", index=False)
    theta_w = float((g.gap * g.new_tasks).sum() / g.new_tasks.sum())
    out["weighting"] = {"theta_new_task_weighted_mean_of_gaps": theta_w,
                        "theta_equal_occupation_weights": float(g.gap.mean()),
                        "gaps_zero": int((g.gap.abs() < 1e-12).sum()), "gaps_positive": int((g.gap > 0).sum()),
                        "gaps_negative": int((g.gap < 0).sum())}
    # ---- examples (fixed seed) ---------------------------------------------------------------------
    rng = np.random.default_rng(20261111)
    pick = rng.permutation(new.task_id.astype(str).to_numpy())[:4]
    ex = []
    for tid in pick:
        n = new[new.task_id.astype(str) == tid].iloc[0]
        cmp = comp[comp.pair_id.astype(str) == tid].sort_values("task_id").iloc[0]
        ex.append({"occ_title": n.occ_title, "new_text": n.text, "new_label": n.label_primary,
                   "comp_text": cmp.text, "comp_label": cmp.label_primary, "release": str(n.release)})
    out["examples"] = {"seed": 20261111, "rule": "first four of a seeded permutation of the 59 new task IDs; "
                       "the comparator with the lower task ID", "items": ex}
    # ---- confusion matrices on the validation set --------------------------------------------------
    vi = pd.read_parquet(INT / "rater/validation_items.parquet")[["item_id", "human"]]
    cm = {}
    for name, f in (("primary_qwen", "validation_Qwen3.5-122B-A10B"), ("check_gptoss", "validation_gpt-oss-120b")):
        v = pd.read_parquet(INT / f"rater/{f}.parquet")
        lab = v.apply(modal, axis=1)
        d = vi.merge(pd.DataFrame({"item_id": v.item_id, "rater": lab}), on="item_id").dropna()
        cm[name] = confusion(d.human, d.rater)
    out["confusion_validation"] = cm
    # ---- the author's blind check: chronology ------------------------------------------------------
    a1 = json.loads((INT / "author/ratings_author_attempt1_misread_rubric.json").read_text())
    a2 = json.loads((INT / "author/ratings_author.json").read_text())
    common = sorted(set(a1) & set(a2))
    lab = lambda v: v if isinstance(v, str) else (v.get("label") if isinstance(v, dict) else str(v))
    changed = sum(lab(a1[k]) != lab(a2[k]) for k in common)
    mt = lambda p: pd.Timestamp((INT / p).stat().st_mtime, unit="s", tz="UTC").tz_convert("US/Pacific").isoformat()
    out["author_check"] = {"items_built": mt("author/items.json"),
                           "attempt1_saved": mt("author/ratings_author_attempt1_misread_rubric.json"),
                           "attempt2_saved": mt("author/ratings_author.json"),
                           "attempt1_items": len(a1), "attempt2_items": len(a2),
                           "attempt1_items_reappearing_in_attempt2": len(common),
                           "labels_changed_between_attempts_on_common_items": int(changed)}
    (HERE / "h2_audit.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("flow", "structure", "weighting", "author_check")}, indent=1, default=str))


if __name__ == "__main__":
    main()
