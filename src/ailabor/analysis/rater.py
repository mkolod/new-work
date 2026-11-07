"""Paper 2 rater (preregistration 4.4, 4.5, 13 check 7; config/p2_prereg.yaml `rater`;
papers/p2_new_work/analysis/rater/).

The models (author decision 2026-11-05): Qwen3-30B-A3B-Instruct-2507 primary, Gemma 3 27B IT the
check, each with the three fixed prompt wordings of rater/prompts.yaml at temperature 0, served
locally through an OpenAI-compatible endpoint (vLLM or llama.cpp's llama-server) on the Spark GPU.
**The GPU runs only after the author confirms it is free** (4.4): `validate` and `rate` refuse
without `--gpu-confirmed "<the author's words, date>"`, and every run's start, end and the
confirmation are written to rater/runs.jsonl and logs/.

Subcommands (python -m ailabor.analysis.p2_rater ...):
  pin          record the Hugging Face revision and every file's sha256 of both models from the
               hub's metadata (no download, no account) -> rater/pins.json
  verify DIR   check a downloaded snapshot against pins.json (sha256 of each weight file)
  items        build the validation items (existing Eloundou-labelled tasks of the seeded
               held-out half of O*NET occupations, excluded from H2) -> data/interim/p2/rater/;
               prints counts only
  smoke        CPU only: the whole pipeline on a tiny fake input against a fake local
               endpoint (no model): prompts, HTTP client, parsing, modal label, checkpointing,
               determinism digest, agreement statistics
  validate     rate the validation items with one model (GPU; needs --gpu-confirmed)
  agreement    Cohen's kappa, raw agreement and occupation Spearman against the human labels
  rate         rate the H2 items (after the tag; GPU; needs --gpu-confirmed)

Nothing here reads post-27.2 task text before the tag: the validation items are Eloundou et
al.'s own rated tasks (O*NET 27.2, read for Paper 3; section 0.2); the H2 items exist only after
`p2_run --stage items`, which needs the tag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ailabor.analysis import p2_secondary as sec
from ailabor.utils import io

RATER_DIR = io.ROOT / "papers" / "p2_new_work" / "analysis" / "rater"
PROMPTS = RATER_DIR / "prompts.yaml"
PINS = RATER_DIR / "pins.json"
RUNS = RATER_DIR / "runs.jsonl"
INTERIM = io.paths()["interim"] / "p2" / "rater"
LABEL_RE = re.compile(r"\bE\s*([0-3])\b")
REASON_RE = re.compile(r"\b(cost|institutions|preferences|presence)\b", re.IGNORECASE)
REPOS = {"Qwen3-30B-A3B-Instruct-2507": "Qwen/Qwen3-30B-A3B-Instruct-2507",
         "gemma-3-27b-it": "google/gemma-3-27b-it"}


def prompts() -> dict:
    return yaml.safe_load(PROMPTS.read_text())


def system_message(p: dict | None = None) -> str:
    p = p or prompts()
    return p["added_instruction"].strip() + "\n\n" + p["rubric"].strip()


def messages(prompt: dict, occupation: str, task: str, p: dict | None = None) -> list[dict]:
    """The chat for one item and one prompt wording: system = added instruction + rubric; user =
    the wording with the occupation title and task text (nothing else about the item)."""
    return [{"role": "system", "content": system_message(p)},
            {"role": "user", "content": prompt["user"].format(occupation=occupation,
                                                               task=task).strip()}]


def parse_label(text: str) -> str | None:
    m = LABEL_RE.search(text or "")
    return f"E{m.group(1)}" if m else None


def parse_reason(text: str) -> str | None:
    m = REASON_RE.search(text or "")
    return m.group(1).lower() if m else None


# --------------------------------------------------------------------------- backend

class OpenAIBackend:
    """POST /v1/chat/completions to a local OpenAI-compatible server (vLLM, llama-server).
    Temperature 0, fixed seed, short completions; retries transport errors (never resamples a
    parsed answer)."""

    def __init__(self, base_url: str, model: str, gen: dict, timeout: float = 120.0,
                 retries: int = 3):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model, self.gen, self.timeout, self.retries = model, gen, timeout, retries

    def __call__(self, msgs: list[dict]) -> str:
        body = json.dumps({"model": self.model, "messages": msgs,
                           "temperature": self.gen["temperature"],
                           "max_tokens": self.gen["max_tokens"],
                           "seed": self.gen["seed"]}).encode()
        err = None
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url, data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"]
            except OSError as e:           # URLError, timeouts, connection resets
                err = e
                time.sleep(2 ** k)
        raise RuntimeError(f"endpoint {self.url} failed: {err}")


def rate_items(items: pd.DataFrame, backend, p: dict, out: Path | None = None,
               workers: int = 8, kind: str = "exposure") -> pd.DataFrame:
    """Rate items (columns item_id, occ_title, text) under every prompt wording (kind
    'exposure') or the S4 prompt (kind 'why_human'). Rows are checkpointed to `out` (parquet,
    resumable: items already in it are skipped). Returns item_id, label_<j>, raw_<j>, label
    (modal, for exposure) and score."""
    done = pd.read_parquet(out) if out is not None and out.exists() else None
    todo = items if done is None else items[~items.item_id.isin(done.item_id)]
    plist = p["exposure_prompts"] if kind == "exposure" else [p["why_human_prompt"]]
    parse = parse_label if kind == "exposure" else parse_reason
    lock = threading.Lock()
    rows: list[dict] = []

    def one(r) -> dict:
        res = {"item_id": r.item_id}
        for j, pr in enumerate(plist):
            raw = backend(messages(pr, r.occ_title, r.text, p))
            res[f"raw_{j}"] = raw
            res[f"label_{j}"] = parse(raw)
        return res

    def flush():
        if out is None or not rows:
            return
        cur = pd.DataFrame(rows)
        allr = cur if done is None else pd.concat([done, cur], ignore_index=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        allr.to_parquet(out)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(one, todo.itertuples(index=False))):
            with lock:
                rows.append(res)
                if out is not None and (i + 1) % 500 == 0:
                    flush()
    flush()
    d = pd.DataFrame(rows) if done is None else pd.concat([done, pd.DataFrame(rows)],
                                                          ignore_index=True)
    return finalize(d, kind, len(plist))


def finalize(d: pd.DataFrame, kind: str = "exposure", n_prompts: int = 3) -> pd.DataFrame:
    """Modal label over the prompt wordings (4.4; an item with an unparsed answer has no label
    and is counted) and its beta score; S4: the single prompt's reason."""
    d = d.copy()
    if kind == "exposure":
        labs = [f"label_{j}" for j in range(n_prompts)]
        ok = d[labs].notna().all(axis=1)
        d["label"] = None
        d.loc[ok, "label"] = [sec.modal_label(list(x)) for x in d.loc[ok, labs].itertuples(
            index=False)]
        d["score"] = d.label.map(sec.BETA_SCORE)
    else:
        d["label"] = d.label_0
        d["score"] = np.nan
    return d.sort_values("item_id").reset_index(drop=True)


def digest(r: pd.DataFrame) -> str:
    return sec.ratings_digest(r[["item_id", "label"]].astype(str))


# --------------------------------------------------------------------------- items

def validation_items() -> pd.DataFrame:
    """Section 4.4: existing tasks rated by Eloundou et al. (human_exposure_agg) in the seeded
    held-out half of O*NET occupations (p2_secondary.validation_half on the O*NET 31.0 occupation
    list, seed rater.validation_seed: the same half h2_items excludes). Shuffled with the seed.
    Columns item_id, occ, occ_title, text, task_type, human."""
    from ailabor.analysis import p2_load as P
    from ailabor.analysis import p2_text as T
    c = T.config()
    occ31 = sorted(P.onet_table(c["task_diff"]["last_release"]).occ.unique())
    val, _ = sec.validation_half(occ31, c["rater"]["validation_seed"])
    lab = pd.read_csv(io.latest_pull("eloundou_gpts") / "full_labelset.tsv", sep="\t",
                      index_col=0)
    d = lab[lab["O*NET-SOC Code"].isin(val) & lab.human_exposure_agg.notna()]
    d = pd.DataFrame({"occ": d["O*NET-SOC Code"].to_numpy(), "occ_title": d.Title.to_numpy(),
                      "text": d.Task.to_numpy(), "task_type": d["Task Type"].to_numpy(),
                      "human": d.human_exposure_agg.to_numpy()})
    d = d.sample(frac=1.0, random_state=c["rater"]["validation_seed"]).reset_index(drop=True)
    d["item_id"] = [f"v{i:05d}" for i in range(len(d))]
    d.attrs["n_val_occ"] = len(val)
    return d


SETS = ("h2", "noninc", "r6", "s3")       # item files written by p2_run --stage items


def blind_items(name: str) -> pd.DataFrame:
    """A blinded item file of the items stage (after the tag): item_id, occ_title, text (for S3
    the text is the title-level adaptation of prompts.yaml `title_task`)."""
    b = pd.read_parquet(io.paths()["interim"] / "p2" / f"{name}_items_blind.parquet")
    return pd.DataFrame({"item_id": b["item"], "occ_title": b.occ_title, "text": b.text})


def ratings_path(name: str, kind: str, role: str) -> Path:
    """data/interim/p2/ratings/<set>_<kind>_<role>.parquet (item, label, score), read by
    p2_analysis.run_all."""
    return io.paths()["interim"] / "p2" / "ratings" / f"{name}_{kind}_{role}.parquet"


# --------------------------------------------------------------------------- pins

def pin(repos: dict = REPOS) -> dict:
    """Revision (commit sha) and per-file sha256 (LFS) or git blob id of each model, from the
    Hugging Face hub's public metadata (no download; no token is sent)."""
    from huggingface_hub import HfApi
    api = HfApi()
    out = {"pinned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}
    for name, rid in repos.items():
        i = api.model_info(rid, files_metadata=True, token=False)
        files = {s.rfilename: {"size": s.size, "sha256": s.lfs.sha256 if s.lfs else None,
                               "blob_id": s.blob_id} for s in i.siblings}
        out["models"][name] = {
            "repo": rid, "revision": i.sha, "gated": i.gated,
            "license": (i.card_data or {}).get("license") if i.card_data else None,
            "bytes": int(sum(f["size"] or 0 for f in files.values())), "files": files}
    PINS.write_text(json.dumps(out, indent=1))
    return out


def verify(model: str, snapshot: Path) -> dict:
    """sha256 of every pinned LFS file in a downloaded snapshot directory."""
    p = json.loads(PINS.read_text())["models"][model]
    bad, ok = [], 0
    for f, meta in p["files"].items():
        if not meta["sha256"]:
            continue
        path = snapshot / f
        if not path.exists() or io.sha256_file(path) != meta["sha256"]:
            bad.append(f)
        else:
            ok += 1
    return {"model": model, "revision": p["revision"], "ok": ok, "bad_or_missing": bad}


# --------------------------------------------------------------------------- ledger

def ledger(entry: dict) -> None:
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _gpu_run(args, items: pd.DataFrame, out: Path, phase: str,
             kind: str = "exposure") -> pd.DataFrame:
    if not args.gpu_confirmed:
        raise SystemExit("the rater uses the shared Spark GPU: pass --gpu-confirmed with the "
                         "author's confirmation that it is free (preregistration 4.4)")
    p = prompts()
    pins = json.loads(PINS.read_text())["models"][args.model]
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ledger({"event": "start", "phase": phase, "model": args.model,
            "revision": pins["revision"], "served_as": args.served_name or args.model,
            "base_url": args.base_url, "n_items": len(items), "utc": start,
            "gpu_confirmed": args.gpu_confirmed, "prompts_sha256": io.sha256_file(PROMPTS)})
    be = OpenAIBackend(args.base_url, args.served_name or args.model, p["generation"])
    t0 = time.time()
    r = rate_items(items, be, p, out=out, workers=args.workers, kind=kind)
    rep = None
    if args.determinism:
        sub = items.sample(n=min(args.determinism, len(items)),
                           random_state=p["generation"]["seed"])
        r2 = rate_items(sub, be, p, out=None, workers=args.workers, kind=kind)
        rep = {"n": len(sub), "same": digest(r2) == digest(r[r.item_id.isin(sub.item_id)])}
    ledger({"event": "end", "phase": phase, "model": args.model, "utc":
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0),
            "unparsed": int(r[[c for c in r if c.startswith("label_")]].isna().any(axis=1).sum()),
            "digest": digest(r), "determinism": rep})
    return r


# --------------------------------------------------------------------------- smoke (CPU only)

class FakeServer:
    """A local OpenAI-compatible endpoint with no model: answers a deterministic label derived
    from a hash of the user message (or a reason for the S4 prompt). For the CPU smoke test."""

    def __init__(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(n))
                u = body["messages"][-1]["content"]
                h = int(hashlib.sha256(u.encode()).hexdigest(), 16)
                ans = (["cost", "institutions", "preferences", "presence"][h % 4]
                       if "primary reason" in u else f"E{h % 4}")
                out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def fake_items(n: int = 24, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    occ = [f"99-{i:04d}.00" for i in range(6)]
    return pd.DataFrame({"item_id": [f"f{i:04d}" for i in range(n)],
                         "occ": rng.choice(occ, n), "occ_title": "Fake occupation",
                         "text": [f"Fake task number {i}." for i in range(n)],
                         "human": rng.choice(["E0", "E1", "E2"], n)})


def smoke(out_dir: Path | None = None, n: int = 24) -> dict:
    """CPU-only end-to-end check on a tiny fake input: no model, no GPU."""
    p = prompts()
    srv = FakeServer()
    try:
        be = OpenAIBackend(srv.url, "fake", p["generation"])
        items = fake_items(n)
        out = (out_dir or INTERIM / "smoke") / "ratings.parquet"
        if out.exists():
            out.unlink()
        half = rate_items(items.iloc[: n // 2], be, p, out=out, workers=4)
        full = rate_items(items, be, p, out=out, workers=4)          # resumes from the file
        again = rate_items(items, be, p, out=None, workers=4)
        why = rate_items(items.iloc[:4], be, p, out=None, workers=2, kind="why_human")
        m = full.merge(items[["item_id", "human", "occ"]], on="item_id")
        stats = sec.validation_stats(m.label, m.human, m.occ)
        return {"items": len(full), "resumed_from": len(half), "labels": sorted(full.label.unique()),
                "deterministic": digest(full) == digest(again), "kappa3": stats["kappa3"],
                "why_human": sorted(why.label.unique()), "endpoint": "fake (no model)"}
    finally:
        srv.close()


# --------------------------------------------------------------------------- CLI

def T_cfg() -> dict:
    from ailabor.analysis import p2_text as T
    return T.config()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pin")
    v = sub.add_parser("verify")
    v.add_argument("model")
    v.add_argument("snapshot", type=Path)
    sub.add_parser("items")
    sub.add_parser("smoke")
    for name in ("validate", "rate"):
        s = sub.add_parser(name)
        if name == "rate":
            s.add_argument("--set", required=True, choices=SETS)
            s.add_argument("--kind", default="exposure", choices=["exposure", "why_human"])
        s.add_argument("--model", required=True, choices=sorted(REPOS))
        s.add_argument("--base-url", default="http://127.0.0.1:8090")
        s.add_argument("--served-name")
        s.add_argument("--workers", type=int, default=16)
        s.add_argument("--determinism", type=int, default=200)
        s.add_argument("--gpu-confirmed", default="")
    g = sub.add_parser("agreement")
    g.add_argument("--model", required=True, choices=sorted(REPOS))
    a = ap.parse_args(argv)
    if a.cmd == "pin":
        r = pin()
        print(json.dumps({k: {x: v[x] for x in ("repo", "revision", "gated", "license", "bytes")}
                          for k, v in r["models"].items()}, indent=1))
    elif a.cmd == "verify":
        print(json.dumps(verify(a.model, a.snapshot), indent=1))
    elif a.cmd == "items":
        d = validation_items()
        INTERIM.mkdir(parents=True, exist_ok=True)
        d.to_parquet(INTERIM / "validation_items.parquet")
        print(json.dumps({"items": len(d), "occupations": int(d.occ.nunique()),
                          "held_out_half": d.attrs["n_val_occ"],
                          "calls_per_model": 3 * len(d)}, indent=1))
    elif a.cmd == "smoke":
        print(json.dumps(smoke(), indent=1))
    elif a.cmd == "validate":
        items = pd.read_parquet(INTERIM / "validation_items.parquet")
        _gpu_run(a, items[["item_id", "occ_title", "text"]],
                 INTERIM / f"validation_{a.model}.parquet", "validation")
    elif a.cmd == "agreement":
        items = pd.read_parquet(INTERIM / "validation_items.parquet")
        r = finalize(pd.read_parquet(INTERIM / f"validation_{a.model}.parquet"))
        m = r.merge(items[["item_id", "human", "occ"]], on="item_id").dropna(subset=["label"])
        print(json.dumps(sec.validation_stats(m.label, m.human, m.occ), indent=1))
    elif a.cmd == "rate":
        from ailabor.analysis import p2_load as P
        P.text_allowed()
        role = "primary" if a.model == T_cfg()["rater"]["primary"] else "check"
        out = ratings_path(a.set, a.kind, role)
        raw = out.with_name(out.stem + "_raw.parquet")
        r = _gpu_run(a, blind_items(a.set), raw, f"{a.set}:{a.kind}", kind=a.kind)
        r.rename(columns={"item_id": "item"})[["item", "label", "score"]].to_parquet(out)


if __name__ == "__main__":
    main()
