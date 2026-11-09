"""Paper 2 rater validation analyses (pre-freeze, exploratory; docs/decisions.md 2026-11-08/09).

Run from the worktree root:
    PYTHONPATH=src taskset -c 0,1,5-9,15-19 ~/ai-labor-program/.venv/bin/python \
        papers/p2_new_work/analysis/rater/validation_analysis.py

Reads data/interim/p2/rater/validation_*.parquet, the frontier-chat replies and the pinned Eloundou
et al. label file; writes small CSV/MD tables to papers/p2_new_work/analysis/rater/results/.

1. Full-set descriptives for each local rater (parallel to the logged Qwen3.5 descriptives).
2. The 300-item comparison (human, GPT-6 Astra, Fable 5.1, Qwen3.5, gpt-oss): 2,000-draw item
   bootstrap, seed 3, paired differences on the same draws (as in the earlier comparison).
3. The GPT-4-label lineage check exactly as specified in commit 3288b83 (bootstrap seed 20261109).
4. Determinism: what the run ledger recorded (the rerun labels were not saved).

Missing labels (author decision 2026-11-09): as `p2_rater.finalize`, the modal label is taken over
the wordings with a usable label (the first usable one with no mode), and an item is missing only
if no wording has a label. The superseded rule (no modal label if any wording is missing,
2026-11-07/08) is computed beside it (`oldrule_*`) so the old numbers stay visible.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ailabor.analysis import p2_secondary as sec

ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "data/interim/p2/rater"
HERE = Path(__file__).resolve().parent
FC = HERE / "frontier_chat"
OUT = HERE / "results"
ELOUNDOU = ROOT / "data/raw/eloundou_gpts/2026-10-24/full_labelset.tsv"
LOCAL = {"qwen": "Qwen3.5-122B-A10B", "gptoss": "gpt-oss-120b"}
WORD = ["label_0", "label_1", "label_2"]
B, SEED_CMP, SEED_LIN = 2000, 3, 20261109


def fold(x):
    return pd.Series(x, dtype=object).replace("E3", "E2").to_numpy()


def modal(df: pd.DataFrame) -> np.ndarray:
    """As p2_rater.finalize (author decision 2026-11-09): the mode over the wordings with a usable
    label, the first usable label with no mode, missing only if no wording has a label."""
    return np.array([sec.modal_label(list(x)) for x in df[WORD].itertuples(index=False)],
                    dtype=object)


def modal_complete(df: pd.DataFrame) -> np.ndarray:
    """The superseded rule (2026-11-07 to 2026-11-09), kept to show the old numbers: no modal
    label if any wording is missing."""
    ok = df[WORD].notna().all(axis=1).to_numpy()
    out = np.array([None] * len(df), dtype=object)
    out[ok] = [sec.modal_label(list(x)) for x in df.loc[ok, WORD].itertuples(index=False)]
    return out


def parse_reply(txt: str) -> dict:
    d = {}
    for line in txt.splitlines():
        m = re.match(r"\s*(v\d{5})\s*,\s*(.*?)\s*$", line)
        if m:
            labs = set(re.findall(r"E[0-3]", m.group(2)))
            d[m.group(1)] = labs.pop() if len(labs) == 1 else None
    return d


CODE = {"E0": 0, "E1": 1, "E2": 2}


def codes(x) -> np.ndarray:
    return np.array([CODE[v] for v in x], dtype=np.int64)


def kappa_codes(a: np.ndarray, b: np.ndarray) -> float:
    """sec.cohen_kappa on integer-coded labels (same formula; checked against it in main)."""
    n = len(a)
    po = np.mean(a == b)
    pe = float(np.dot(np.bincount(a, minlength=3), np.bincount(b, minlength=3))) / n / n
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def boot_kappas(raters: dict, ref: np.ndarray, seed: int) -> dict:
    """κ3 of each rater against `ref` on B item-bootstrap draws (same draws for all raters)."""
    n = len(ref)
    rng = np.random.default_rng(seed)
    ks = {k: np.empty(B) for k in raters}
    cr, cref = {k: codes(v) for k, v in raters.items()}, codes(ref)
    for k in raters:
        assert abs(kappa_codes(cr[k], cref) - sec.cohen_kappa(raters[k], ref)) < 1e-12
    for b in range(B):
        ix = rng.choice(n, n, replace=True)
        for k in raters:
            ks[k][b] = kappa_codes(cr[k][ix], cref[ix])
    return ks


def ci(x) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def occ_beta(lab, occ) -> pd.Series:
    return pd.Series([sec.BETA_SCORE[x] for x in lab]).groupby(np.asarray(occ)).mean()


# --------------------------------------------------------------------------- 1. full set

def full_set(it: pd.DataFrame, df: pd.DataFrame, name: str) -> dict:
    df = df.set_index("item_id").loc[it.item_id].reset_index()
    h = fold(it.human)
    res = {"rater": name, "n_items": len(df)}
    # missing by wording
    for j, c in enumerate(WORD):
        miss = df[c].isna()
        res[f"missing_w{j}"] = int(miss.sum())
        res[f"missing_w{j}_share"] = float(miss.mean())
        res[f"truncated_w{j}"] = int((df[f"finish_{j}"] == "length").sum())
    m = modal(df)
    ok = np.array([x is not None for x in m])
    res["n_modal"] = int(ok.sum())
    res["n_no_modal"] = int((~ok).sum())
    v = sec.validation_stats(pd.Series(m[ok]), pd.Series(h[ok]), it.occ[ok])
    res.update({f"modal_{k}": val for k, val in v.items()})
    # per wording, on that wording's labelled items
    for j, c in enumerate(WORD):
        okj = df[c].notna().to_numpy()
        res[f"kappa3_w{j}"] = sec.validation_stats(pd.Series(fold(df[c][okj])), pd.Series(h[okj]),
                                                   it.occ[okj])["kappa3"]
    # superseded rule (any missing wording -> no modal label), shown beside the new numbers
    mc = modal_complete(df)
    okc = np.array([x is not None for x in mc])
    vc = sec.validation_stats(pd.Series(mc[okc]), pd.Series(h[okc]), it.occ[okc])
    res.update({f"oldrule_{k}": val for k, val in vc.items()})
    res["n_all_three_wordings"] = int(okc.sum())
    # human label of the items with a wording missing (the items the old rule dropped)
    res["human_shares_any_wording_missing"] = pd.Series(h[~okc]).value_counts(
        normalize=True).round(4).to_dict()
    res["human_shares_all_three_wordings"] = pd.Series(h[okc]).value_counts(
        normalize=True).round(4).to_dict()
    # wording agreement (items with all three wordings; unchanged by the 2026-11-09 rule)
    W = np.column_stack([fold(df[c]) for c in WORD])[okc]
    un = (W[:, 0] == W[:, 1]) & (W[:, 1] == W[:, 2])
    nomode = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    res["wordings_unanimous"] = float(un.mean())
    res["wordings_no_mode"] = float(nomode.mean())
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        res[f"kappa_w{a}_w{b}"] = sec.cohen_kappa(W[:, a], W[:, b])
    hc, mc3 = h[okc], mc[okc]
    res["agree_human_if_unanimous"] = float(np.mean(mc3[un] == hc[un]))
    res["agree_human_if_split"] = float(np.mean(mc3[~un] == hc[~un]))
    hk, mk = h[ok], m[ok]
    # by task type
    tt = it.task_type.fillna("(none)").to_numpy()[ok]
    for t in sorted(set(tt)):
        s = tt == t
        res[f"kappa3_{t}"] = sec.cohen_kappa(mk[s], hk[s])
        res[f"n_{t}"] = int(s.sum())
    # occupations
    occ = it.occ.to_numpy()[ok]
    rb, hb = occ_beta(mk, occ), occ_beta(hk, occ)
    res["n_occ"] = len(rb)
    res["median_tasks_per_occ"] = float(pd.Series(occ).value_counts().median())
    res["mean_beta_human"] = float(hb.mean())
    res["mean_beta_rater"] = float(rb.mean())
    res["pearson_occ"] = float(stats.pearsonr(rb, hb).statistic)
    res["spearman_occ"] = float(stats.spearmanr(rb, hb).statistic)
    res["slope_rater_on_human"] = float(np.polyfit(hb.to_numpy(), rb.to_numpy(), 1)[0])
    # SOC-group tilt: mean over the group's occupations of (rater - human) occupation beta
    t = pd.DataFrame({"soc": [o[:2] for o in rb.index], "tilt": rb - hb, "h": hb})
    g = t.groupby("soc").agg(tilt=("tilt", "mean"), human=("h", "mean"), n_occ=("h", "size"))
    # logged Qwen figure (-0.361): Spearman across occupations of (rater - human) beta with human beta
    res["tilt_spearman_with_human_level_occ"] = float(stats.spearmanr(rb - hb, hb).statistic)
    res["tilt_spearman_with_human_level_socgroups"] = float(
        stats.spearmanr(g.tilt, g.human).statistic)
    res["tilt"] = g.sort_values("tilt").round(4).reset_index().to_dict("records")
    # label shares
    res["label_shares_rater"] = pd.Series(mk).value_counts(normalize=True).round(4).to_dict()
    res["label_shares_human"] = pd.Series(hk).value_counts(normalize=True).round(4).to_dict()
    return res, m, df


# --------------------------------------------------------------------------- 2. the 300

def subset_300(it, labels: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    ids = pd.read_csv(FC / "subset_ids.csv").item_id
    s = it.set_index("item_id").loc[ids].reset_index()
    h = fold(s.human)
    raters = {k: fold(pd.Series(v).reindex(ids).to_numpy()) for k, v in labels.items()}
    miss = {k: int(sum(x is None for x in v)) for k, v in raters.items()}
    # majority of the four models (Astra, Fable, Qwen modal, gpt-oss modal); ties -> no majority,
    # reported; majority of the earlier three as logged (Astra, Fable, Qwen modal) via modal_label
    mods = ["astra", "fable", "qwen_modal", "gptoss_modal"]
    maj4 = []
    for i in range(len(ids)):
        labs = [raters[k][i] for k in mods if raters[k][i] is not None]
        vals, cnt = np.unique(labs, return_counts=True)
        top = vals[cnt == cnt.max()]
        maj4.append(str(top[0]) if len(top) == 1 else None)
    maj4 = np.array(maj4, dtype=object)
    maj3 = np.array([sec.modal_label([raters["astra"][i], raters["fable"][i], raters["qwen_modal"][i]])
                     for i in range(len(ids))], dtype=object)
    maj3g = np.array([sec.modal_label([raters["astra"][i], raters["fable"][i],
                                       raters["gptoss_modal"][i]])
                      if raters["gptoss_modal"][i] is not None else None
                      for i in range(len(ids))], dtype=object)
    raters["maj_astra_fable_qwen"] = maj3
    raters["maj_astra_fable_gptoss"] = maj3g
    raters["maj_4models_strict"] = maj4
    rows = []
    # common items: every rater has a label (gpt-oss modal can be missing)
    core = ["astra", "fable", "qwen_modal", "qwen_p1", "gptoss_modal", "gptoss_p1"]
    common = np.all([[x is not None for x in raters[k]] for k in core], axis=0)
    for k, r in raters.items():
        ok = np.array([x is not None for x in r])
        v = sec.validation_stats(pd.Series(r[ok]), pd.Series(h[ok]), s.occ[ok])
        sh = pd.Series(r[ok]).value_counts(normalize=True)
        rows.append({"rater": k, "n": int(ok.sum()), "missing": int((~ok).sum()),
                     **{x: v[x] for x in ["kappa3", "agree3", "kappa_e1", "agree_e1",
                                          "spearman_occ", "n_occ"]},
                     **{f"share_{c}": float(sh.get(c, 0.0)) for c in ["E0", "E1", "E2"]}})
    hs = pd.Series(h).value_counts(normalize=True)
    rows.append({"rater": "human", "n": len(h), "missing": 0,
                 **{f"share_{c}": float(hs.get(c, 0.0)) for c in ["E0", "E1", "E2"]}})
    tab = pd.DataFrame(rows)
    # bootstrap on all 300 items (seed 3, 2,000 draws, the draws of the earlier comparison); in
    # each draw a rater's κ3 uses the drawn items it labelled, and a paired difference uses the
    # drawn items both raters labelled (all 300 unless gpt-oss modal is in the pair: 9 missing)
    n = len(h)
    lab = {k: np.array([x is not None for x in raters[k]]) for k in core}
    cr = {k: np.array([CODE.get(x, -1) for x in raters[k]]) for k in core}
    ch = codes(h)
    pairs_ = [(a, b) for i, a in enumerate(core) for b in core[i + 1:]]
    kb = {k: np.empty(B) for k in core}
    db = {pq: np.empty(B) for pq in pairs_}
    rng = np.random.default_rng(SEED_CMP)
    for t in range(B):
        ix = rng.choice(n, n, replace=True)
        for k in core:
            j = ix[lab[k][ix]]
            kb[k][t] = kappa_codes(cr[k][j], ch[j])
        for a, b in pairs_:
            j = ix[(lab[a] & lab[b])[ix]]
            db[(a, b)][t] = kappa_codes(cr[a][j], ch[j]) - kappa_codes(cr[b][j], ch[j])
    ci_rows = []
    for k in core:
        pk = sec.cohen_kappa(raters[k][lab[k]], h[lab[k]])
        ci_rows.append({"rater": k, "n": int(lab[k].sum()), "kappa3": pk,
                        "lo": ci(kb[k])[0], "hi": ci(kb[k])[1]})
    diff_rows, pair_rows = [], []
    for a, b in pairs_:
        both = lab[a] & lab[b]
        d0 = (sec.cohen_kappa(raters[a][both], h[both]) - sec.cohen_kappa(raters[b][both], h[both]))
        diff_rows.append({"a": a, "b": b, "n": int(both.sum()), "diff_a_minus_b": d0,
                          "lo": ci(db[(a, b)])[0], "hi": ci(db[(a, b)])[1]})
        pair_rows.append({"a": a, "b": b, "n": int(both.sum()),
                          "kappa3": sec.cohen_kappa(raters[a][both], raters[b][both]),
                          "agree3": float(np.mean(raters[a][both] == raters[b][both]))})
    info = {"n_common": int(common.sum()), "missing": miss}
    return tab, pd.DataFrame(ci_rows), pd.DataFrame(diff_rows), pd.DataFrame(pair_rows), info


# --------------------------------------------------------------------------- 3. lineage

def lineage(it, locals_: dict, frontier: dict) -> tuple[pd.DataFrame, dict]:
    lab = pd.read_csv(ELOUNDOU, sep="\t", index_col=0)
    key = ["O*NET-SOC Code", "Task", "human_exposure_agg"]
    lab = lab[lab.human_exposure_agg.notna()]
    dup = int(lab.duplicated(key, keep=False).sum())
    g = lab.drop_duplicates(key)[key + ["gpt4_exposure"]]
    m = it.merge(g, left_on=["occ", "text", "human"], right_on=key, how="left",
                 validate="one_to_one")
    info = {"eloundou_rows_duplicated_on_key": dup, "unmatched": int(m.gpt4_exposure.isna().sum()),
            "gpt4_column": "gpt4_exposure"}
    gpt4 = m.set_index("item_id").gpt4_exposure
    ids300 = pd.read_csv(FC / "subset_ids.csv").item_id
    rows = []
    for name, (ser, ids) in {**{k: (v, it.item_id) for k, v in locals_.items()},
                             **{k: (v, ids300) for k, v in frontier.items()}}.items():
        r = fold(pd.Series(ser).reindex(ids).to_numpy())
        hh = fold(it.set_index("item_id").human.reindex(ids).to_numpy())
        gg = fold(gpt4.reindex(ids).to_numpy())
        ok = np.array([x is not None for x in r]) & np.array([x is not None and x == x for x in gg])
        r, hh, gg = r[ok], hh[ok], gg[ok]
        n = len(r)
        r, hh, gg = (np.asarray(v, dtype=str) for v in (r, hh, gg))
        cr, ch, cg = codes(r), codes(hh), codes(gg)
        kg, kh = sec.cohen_kappa(r, gg), sec.cohen_kappa(r, hh)
        assert abs(kappa_codes(cr, cg) - kg) < 1e-12 and abs(kappa_codes(cr, ch) - kh) < 1e-12
        rng = np.random.default_rng(SEED_LIN)
        d = np.empty(B)
        for b in range(B):
            ix = rng.choice(n, n, replace=True)
            d[b] = kappa_codes(cr[ix], cg[ix]) - kappa_codes(cr[ix], ch[ix])
        rows.append({"rater": name, "n": n, "kappa3_gpt4": kg, "agree3_gpt4": float(np.mean(r == gg)),
                     "kappa3_human": kh, "agree3_human": float(np.mean(r == hh)),
                     "diff_gpt4_minus_human": kg - kh, "lo": ci(d)[0], "hi": ci(d)[1]})
    # reference: GPT-4 vs human on both item sets
    for nm, ids in [("gpt4_vs_human_9689", it.item_id), ("gpt4_vs_human_300", ids300)]:
        hh = fold(it.set_index("item_id").human.reindex(ids).to_numpy())
        gg = fold(gpt4.reindex(ids).to_numpy())
        rows.append({"rater": nm, "n": len(hh), "kappa3_human": sec.cohen_kappa(gg, hh),
                     "agree3_human": float(np.mean(gg == hh))})
    return pd.DataFrame(rows), info


# --------------------------------------------------------------------------- 4. determinism

def determinism() -> list[dict]:
    out = []
    for line in (HERE / "runs.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "end" and e.get("phase") == "validation":
            out.append({"model": e["model"], "utc": e["utc"], "determinism": e["determinism"],
                        "unparsed": e["unparsed"], "multi_label_calls": e["multi_label_calls"],
                        "truncated_calls": e["truncated_calls"]})
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    it = pd.read_parquet(R / "validation_items.parquet")
    full, modals, frames = {}, {}, {}
    for k, m in LOCAL.items():
        full[k], modals[k], frames[k] = full_set(it, pd.read_parquet(R / f"validation_{m}.parquet"), m)
    # Qwen–gpt-oss agreement (items where both have a modal label; and by wording)
    qm, gm = modals["qwen"], modals["gptoss"]
    ok = np.array([a is not None and b is not None for a, b in zip(qm, gm)])
    qg = {"n": int(ok.sum()), "kappa3_modal": sec.cohen_kappa(qm[ok], gm[ok]),
          "agree3_modal": float(np.mean(qm[ok] == gm[ok]))}
    q1, g1 = map(lambda f: fold(f.label_0), (frames["qwen"], frames["gptoss"]))
    ok1 = np.array([x is not None for x in g1])
    qg.update({"n_p1": int(ok1.sum()), "kappa3_p1": sec.cohen_kappa(q1[ok1], g1[ok1]),
               "agree3_p1": float(np.mean(q1[ok1] == g1[ok1]))})
    qb, gb = occ_beta(qm[ok], it.occ[ok]), occ_beta(gm[ok], it.occ[ok])
    qg["spearman_occ"] = float(stats.spearmanr(qb, gb).statistic)
    qg["pearson_occ"] = float(stats.pearsonr(qb, gb).statistic)
    # the 300
    astra = {}
    for b in range(1, 7):
        astra.update(parse_reply((FC / f"replies/batch_{b}_results.txt").read_text()))
    fable = parse_reply((FC / "replies_fable/fable_reply.txt").read_text())
    ids = it.item_id
    labels = {"astra": astra, "fable": fable,
              "qwen_modal": dict(zip(ids, qm)), "qwen_p1": dict(zip(ids, q1)),
              "gptoss_modal": dict(zip(ids, gm)), "gptoss_p1": dict(zip(ids, g1))}
    tab, cis, diffs, pairs, info300 = subset_300(it, labels)
    # lineage
    lin, lin_info = lineage(it, {k: v for k, v in labels.items()
                                 if k.startswith(("qwen", "gptoss"))},
                            {"astra": astra, "fable": fable})
    # write
    tab.round(4).to_csv(OUT / "subset300_stats.csv", index=False)
    cis.round(4).to_csv(OUT / "subset300_kappa_ci.csv", index=False)
    diffs.round(4).to_csv(OUT / "subset300_kappa_diffs.csv", index=False)
    pairs.round(4).to_csv(OUT / "subset300_model_pairs.csv", index=False)
    lin.round(4).to_csv(OUT / "lineage_gpt4.csv", index=False)
    for k in full:
        pd.DataFrame(full[k].pop("tilt")).to_csv(OUT / f"fullset_tilt_{k}.csv", index=False)
    summary = {"fullset": full, "qwen_gptoss": qg, "subset300_info": info300,
               "lineage_info": lin_info, "determinism": determinism()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    for t in (tab, cis, diffs, pairs, lin):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
