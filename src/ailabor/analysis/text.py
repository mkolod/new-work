"""The paper text rules (preregistration/new_work.md, sections 4.1-4.3): the title normaliser, title
matching against a reference index (exact, fuzzy, within-code, and the Autor-Chin-Salomons-
Seegmiller definition), the task-diff rule for new O*NET task statements, the AI-mention flag, the
AI-title and COVID keyword flags, and the stratified comparator draw.

Everything here is deterministic given config/new_work_prereg.yaml (and the comparator seed). Tested on
synthetic titles and statements in tests/unit/test_titles.py; no real title or task text has been
read (section 0.3).

token_set_ratio follows rapidfuzz.fuzz.token_set_ratio (v3, no processor); rapidfuzz itself is used
when installed, and the pure-Python version below otherwise (same algorithm: Indel similarity of
the sorted intersection and differences).
"""
from __future__ import annotations

import itertools
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CONFIG = Path(__file__).resolve().parents[3] / "config" / "new_work_prereg.yaml"


@lru_cache(maxsize=1)
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


# --------------------------------------------------------------------------- similarity

def _lcs_len(a: str, b: str) -> int:
    """Length of the longest common subsequence of characters (bit-parallel, Hyyro 2004)."""
    if not a or not b:
        return 0
    masks: dict[str, int] = {}
    for i, ch in enumerate(a):
        masks[ch] = masks.get(ch, 0) | (1 << i)
    full = (1 << len(a)) - 1
    S = full
    for ch in b:
        m = masks.get(ch, 0)
        u = S & m
        S = ((S + u) | (S - u)) & full
    return len(a) - (S).bit_count()


def indel_ratio(a: str, b: str) -> float:
    """rapidfuzz fuzz.ratio: 100 * (1 - Indel distance / (len a + len b))."""
    tot = len(a) + len(b)
    if tot == 0:
        return 100.0
    dist = tot - 2 * _lcs_len(a, b)
    return 100.0 * (1.0 - dist / tot)


def _token_set_ratio_py(s1: str, s2: str) -> float:
    a, b = set(s1.split()), set(s2.split())
    if not a or not b:
        return 0.0
    inter = sorted(a & b)
    dab, dba = sorted(a - b), sorted(b - a)
    if inter and (not dab or not dba):
        return 100.0
    sab, sba = " ".join(dab), " ".join(dba)
    sect = " ".join(inter)
    ls = len(sect)
    lab = ls + (ls != 0) + len(sab)
    lba = ls + (ls != 0) + len(sba)
    dist = len(sab) + len(sba) - 2 * _lcs_len(sab, sba)
    res = 100.0 * (1.0 - dist / (lab + lba)) if (lab + lba) else 0.0
    if not ls:
        return res
    r_ab = 100.0 * (1.0 - ((ls != 0) + len(sab)) / (ls + lab))
    r_ba = 100.0 * (1.0 - ((ls != 0) + len(sba)) / (ls + lba))
    return max(res, r_ab, r_ba)


try:  # pragma: no cover - depends on the environment
    from rapidfuzz import fuzz as _rf_fuzz

    def token_set_ratio(s1: str, s2: str) -> float:
        return float(_rf_fuzz.token_set_ratio(s1, s2))
    HAVE_RAPIDFUZZ = True
except ImportError:
    token_set_ratio = _token_set_ratio_py
    HAVE_RAPIDFUZZ = False


def default_process(s: str) -> str:
    """rapidfuzz utils.default_process: lower case, non-alphanumerics to spaces, trimmed. Applied to
    task statements before the task-diff rule (decision 2026-10-29)."""
    return re.sub(r"[^0-9a-z]+", " ", str(s).lower()).strip()


# --------------------------------------------------------------------------- titles (4.1)

def _singular(w: str, exceptions: frozenset) -> str:
    if w in exceptions or len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "ches", "shes", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def normalise_title(title: str) -> str:
    """Section 4.1: lower case; strip parenthetical text and punctuation; expand the fixed
    abbreviations; drop seniority and grade words (and listed names); singularise the last word."""
    c = config()["title_normaliser"]
    s = str(title).lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^0-9a-z]+", " ", s)
    toks = []
    for t in s.split():
        toks.extend(c["abbreviations"].get(t, t).split())
    drop = set(c["drop_words"])
    toks = [t for t in toks if t not in drop]
    s = " ".join(toks)
    for name in c.get("drop_names") or []:
        s = re.sub(rf"\b{re.escape(name)}\b", " ", s)
    toks = s.split()
    if toks:
        toks[-1] = _singular(toks[-1], frozenset(c["singular_exceptions"]))
    return " ".join(toks)


def _phrase_regex(words: list[str]) -> re.Pattern:
    alts = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"(?<![0-9a-z])(?:" + "|".join(alts) + r")(?![0-9a-z])")


def ai_title(norm_title: str) -> bool:
    """Section 4.1 (S2): whole-word match of the AI-title keyword list on a normalised title."""
    return bool(_phrase_regex(config()["ai_title_keywords"]).search(norm_title))


def covid_title(norm_title: str) -> bool:
    """Section 6.5 robustness 4: whole-word match of the COVID keyword list (DRAFT list)."""
    return bool(_phrase_regex(config()["covid_keywords"]).search(norm_title))


def flag_text(text: str) -> str:
    """Section 4.2 (amended 2026-10-29): lower case, punctuation stripped, "ai" expanded as in
    4.1. "ml" is not expanded (it flagged "mL", millilitres)."""
    ab = config()["title_normaliser"]["abbreviations"]
    toks = re.sub(r"[^0-9a-z]+", " ", str(text).lower()).split()
    out = []
    for t in toks:
        out.extend((ab[t] if t == "ai" else t).split())
    return " ".join(out)


def ai_mention(statement: str) -> bool:
    """Section 4.2: the AI-mention flag (D-2.1), whole words or phrases only; deterministic. The
    case-sensitive terms (only "ML", machine learning) are matched as whole words in the original
    text, so "mL" and "ml" (millilitres) are never flagged (author decision 2026-10-29)."""
    if _phrase_regex(config()["ai_mention_keywords"]).search(flag_text(statement)):
        return True
    for w in config().get("ai_mention_case_sensitive") or []:
        if re.search(rf"(?<![0-9A-Za-z]){re.escape(w)}(?![0-9A-Za-z])", str(statement)):
            return True
    return False


# Deviation 3 (docs/decisions.md, 2026-11-09): the alphabetical index prints titles with its own
# conventions, so each entry also contributes the forms below (forms are only added), and titles are
# matched on their sorted tokens.
_SEE = re.compile(r'\s+See\s+".*$')
_EDU = re.compile(r"\s+(less than high school diploma|high school diploma or some college and no degree|"
                  r"some college no degree|less than (associate|bachelors) degree|"
                  r"(associate|bachelors|masters) degree or higher)\s*$", re.I)
_RESID = re.compile(r"\s+(other specified or ns|ns)\s*$", re.I)


def index_forms(title) -> list[str]:
    """Deviation 3, rules 1-3: the entry as printed, without a `See "Y"` cross-reference, without
    the text from the first backslash, and without a trailing education or residual qualifier."""
    t = str(title)
    forms = {t}
    s1 = _SEE.sub("", t)
    for f in (s1, s1.split("\\")[0]):
        forms.add(f)
        e = _EDU.sub("", f)
        forms.add(e)
        forms.add(_RESID.sub("", e))
    return sorted(f.strip() for f in forms if f.strip())


def match_key(norm: str) -> str:
    """Deviation 3, rule 4: a normalised title's sorted tokens (word order ignored)."""
    return " ".join(sorted(norm.split()))


class TitleIndex:
    """A reference index R(t): normalised titles with their occupation codes (deviation 3: every
    printed form of each entry, keyed by match_key)."""

    def __init__(self, titles: pd.DataFrame, title_col: str = "title", code_col: str = "code"):
        d = titles[[title_col, code_col]].copy()
        d[title_col] = d[title_col].map(index_forms)
        d = d.explode(title_col)
        d["norm"] = d[title_col].map(lambda t: match_key(normalise_title(t)))
        d = d[d.norm != ""]
        self.all = frozenset(d.norm)
        self.by_code = {c: frozenset(g.norm) for c, g in d.groupby(code_col)}
        self.norm_code = d[["norm", code_col]].drop_duplicates().rename(columns={code_col: "code"})
        # token -> titles, to restrict fuzzy comparisons to titles sharing a token
        inv: dict[str, set] = {}
        for t in self.all:
            for w in set(t.split()):
                inv.setdefault(w, set()).add(t)
        self.inv = inv

    def candidates(self, norm: str, code=None) -> set:
        pool = set()
        for w in set(norm.split()):
            pool |= self.inv.get(w, set())
        if code is not None:
            pool &= self.by_code.get(code, frozenset())
        return pool


def is_new_title(norm: str, index: TitleIndex, rule: str = "exact", code=None,
                 threshold: float | None = None) -> bool:
    """Section 4.1. rule "exact" (primary: no match in any code), "fuzzy" (token_set_ratio >=
    threshold, default 90, in any code), "within_code" (exact match within the write-in's code).
    Deviation 3: compared on match_key."""
    norm = match_key(norm)
    if rule == "exact":
        return norm not in index.all
    if rule == "within_code":
        return norm not in index.by_code.get(code, frozenset())
    if rule == "fuzzy":
        thr = threshold if threshold is not None else config()["title_matching"]["fuzzy_threshold"]
        if norm in index.all:
            return False
        # token_set_ratio is 0 without a shared token unless the difference strings are close;
        # titles with no shared token are also compared when the title is short (<= 2 tokens).
        pool = index.candidates(norm) if len(norm.split()) > 2 else index.all
        return not any(token_set_ratio(norm, t) >= thr for t in pool)
    raise ValueError(rule)


def acss_new(norm: str, code, index: TitleIndex, earlier: TitleIndex, threshold: float) -> bool:
    """Section 4.1 (d), Autor-Chin-Salomons-Seegmiller (2026): link the write-in to its closest title
    in R(t) within its own code; new work if that title is absent from the edition before R(t) and
    the match score passes the threshold. Deviation 3: compared on match_key."""
    norm = match_key(norm)
    pool = index.by_code.get(code, frozenset())
    if not pool:
        return False
    best, score = None, -1.0
    for t in sorted(pool):
        s = token_set_ratio(norm, t)
        if s > score:
            best, score = t, s
    return bool(score >= threshold and best not in earlier.by_code.get(code, frozenset()))


def count_new_titles(writeins: pd.DataFrame, index: TitleIndex, rule: str = "exact",
                     threshold: float | None = None, drop_covid: bool = False) -> pd.DataFrame:
    """Section 4.1, counts: k (new titles) and n (write-ins with a valid title) by code. writeins has
    columns title, code. Blank and placeholder entries are dropped by valid_title()."""
    d = writeins.copy()
    d["norm"] = d.title.map(normalise_title)
    d = d[d.title.map(valid_title) & (d.norm != "")]
    if drop_covid:
        d = d[~d.norm.map(covid_title)]
    d["new"] = [is_new_title(t, index, rule, c, threshold) for t, c in zip(d.norm, d.code)]
    return d.groupby("code").agg(k=("new", "sum"), n=("new", "size")).reset_index()


_PLACEHOLDER = re.compile(r"^(same( as (above|before|previous))?|see above|ditto|n ?a|none|"
                          r"unknown|dk|refused|illegible|x+|\?+|-+)$")


def valid_title(title) -> bool:
    """Section 4.1: blank, illegible and "same as above"-type entries are dropped (fixed rule)."""
    if title is None or (isinstance(title, float) and np.isnan(title)):
        return False
    s = re.sub(r"[^0-9a-z?x -]+", "", str(title).lower()).strip()
    return bool(s) and not _PLACEHOLDER.match(s)


def index_additions(new_index: pd.DataFrame, old_index: pd.DataFrame) -> pd.DataFrame:
    """Section 4.1 (e): by code, the number of normalised titles in the newer index edition that are
    absent from the older one (any code)."""
    old = TitleIndex(old_index)
    nw = TitleIndex(new_index)
    rows = [(c, sum(t not in old.all for t in ts)) for c, ts in nw.by_code.items()]
    return pd.DataFrame(rows, columns=["code", "added"])


# --------------------------------------------------------------------------- tasks (4.2-4.3)

def _month(s) -> pd.Period:
    return pd.Period(pd.Timestamp(s), "M")


def update_events(releases: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Section 4.2. releases: [(release, statements)] in release order; statements have columns occ,
    task_id, text, date, domain_source, task_type. An occupation is updated at a release when its
    statements carry a Date absent from the previous release; the statements with that Date are
    the update. Returns the update's statements with the release and the previous release."""
    out = []
    for (r0, d0), (r1, d1) in itertools.pairwise(releases):
        old_dates = d0.groupby("occ").date.agg(lambda s: set(s.astype(str)))
        for occ, g in d1.groupby("occ"):
            seen = old_dates.get(occ, set())
            new_dates = set(g.date.astype(str)) - seen
            if not new_dates:
                continue
            upd = g[g.date.astype(str).isin(new_dates)].copy()
            upd["release"], upd["prev_release"] = r1, r0
            out.append(upd)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def window(date) -> str | None:
    """Section 4.2: "pre" (2016-01 to 2022-11), "post" (2023-01 on), None otherwise (2022-12
    excluded; before 2016 out of scope)."""
    c = config()["task_diff"]
    m = _month(date)
    if _month(c["pre_window"][0]) <= m <= _month(c["pre_window"][1]):
        return "pre"
    if m >= _month(c["post_window_start"]):
        return "post"
    return None


def new_tasks(releases: list[tuple[str, pd.DataFrame]], threshold: float | None = None,
              primary_sources: list[str] | None = None) -> pd.DataFrame:
    """Section 4.2 [Q9]: statements in an update whose highest token_set_ratio (after
    default_process) to any statement of the same occupation in the release immediately before is
    below the threshold (80). Columns added: max_sim, new (similarity rule), incumbent (Domain
    Source in the primary list), window, ai_flag. The H2 sample is new & incumbent."""
    c = config()["task_diff"]
    thr = c["threshold"] if threshold is None else threshold
    prim = set(primary_sources or c["domain_source_primary"])
    ups = update_events(releases)
    if ups.empty:
        return ups
    prev = dict(releases)
    sims = []
    for (occ, r0), g in ups.groupby(["occ", "prev_release"], sort=False):
        p = prev[r0]
        old = [default_process(t) for t in p.loc[p.occ == occ, "text"]]
        for idx, t in zip(g.index, g.text):
            tp = default_process(t)
            sims.append((idx, max((token_set_ratio(tp, o) for o in old), default=0.0)))
    s = pd.Series(dict(sims))
    ups["max_sim"] = s.reindex(ups.index)
    ups["new"] = ups.max_sim < thr
    ups["incumbent"] = ups.domain_source.isin(prim)
    ups["window"] = ups.date.map(window)
    ups["ai_flag"] = ups.text.map(ai_mention)
    return ups


def draw_comparators(new: pd.DataFrame, releases: list[tuple[str, pd.DataFrame]],
                     per_new: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Section 4.3: for each new task, `per_new` (2) existing tasks of the same occupation from the
    release immediately before its update, stratified by Task Type in proportion to that release
    (largest-remainder allocation per update), without replacement within an update while the
    stratum lasts (then with replacement). Returns comparator rows with the new task they belong
    to (pair_id) and their own ai_flag."""
    c = config()["comparator"]
    per_new = per_new or c["per_new_task"]
    rng = np.random.default_rng(c["seed"] if seed is None else seed)
    prev = dict(releases)
    out = []
    for (occ, r0), g in new.sort_values(["occ", "prev_release", "task_id"]).groupby(
            ["occ", "prev_release"], sort=True):
        pool = prev[r0][prev[r0].occ == occ].sort_values("task_id")
        m = per_new * len(g)
        shares = pool.task_type.value_counts(normalize=True).sort_index()
        raw = shares * m
        alloc = np.floor(raw).astype(int)
        rem = m - alloc.sum()
        if rem > 0:
            order = (raw - alloc).sort_values(ascending=False, kind="stable").index[:rem]
            alloc[order] += 1
        picks = []
        for tt, k in alloc.items():
            if k == 0:
                continue
            st = pool[pool.task_type == tt]
            replace = k > len(st)
            idx = rng.choice(len(st), size=k, replace=replace)
            picks.append(st.iloc[idx])
        picks = pd.concat(picks).sample(frac=1.0, random_state=int(rng.integers(2**31)))
        pairs = np.repeat(g.task_id.to_numpy(), per_new)
        picks = picks.assign(pair_id=pairs, release=g.release.iloc[0], prev_release=r0)
        out.append(picks)
    comp = pd.concat(out, ignore_index=True)
    comp["ai_flag"] = comp.text.map(ai_mention)
    return comp


def h2_sample(new: pd.DataFrame, comp: pd.DataFrame, primary: bool = True) -> pd.DataFrame:
    """Sections 4.2-4.3: the H2 estimation sample. new: incumbent-sourced new tasks of the post
    window; comp: their comparators. primary=True drops flagged new statements with their two
    comparators and any flagged comparator (nothing is redrawn); primary=False keeps all."""
    n = new.assign(is_new=1, pair_id=new.task_id)
    cp = comp.assign(is_new=0)
    if primary:
        keep = set(n.loc[~n.ai_flag, "task_id"])
        n = n[~n.ai_flag]
        cp = cp[cp.pair_id.isin(keep) & ~cp.ai_flag]
    return pd.concat([n, cp], ignore_index=True)
