"""Paper 2 rater (preregistration 4.4, 4.5, 13 check 7; config/p2_prereg.yaml `rater`;
papers/p2_new_work/analysis/rater/).

The models (author decision 2026-11-07, docs/decisions.md): Qwen3.5-122B-A10B (unsloth GGUF
UD-IQ4_XS) primary, gpt-oss-120b (ggml-org GGUF, MXFP4) the check, each with the three fixed
prompt wordings of rater/prompts.yaml, served one at a time by the program's own llama.cpp build
(.local/llama.cpp, llama-server, OpenAI-compatible endpoint) on the Spark GPU. Sampling, thinking
and reasoning settings are each model card's defaults, fixed in config `rater.generation` before
any validation output was seen; they supersede the `generation` block of prompts.yaml (temperature
0, 8 tokens), which was written for non-thinking models. A call cut at max_tokens (finish_reason
"length") or with no parsable label counts as missing for that wording; the modal label is taken
over the usable wordings and an item is missing only if no wording gives a label (author decision
2026-11-09; counted and reported); nothing is resampled. A determinism rerun saves both passes'
labels beside the run's output (`*_determinism.parquet`, fix of 2026-11-09).
**The GPU runs only after the author confirms it is free** (4.4): `timing`, `validate` and `rate`
refuse without `--gpu-confirmed "<the author's words, date>"`, and every run's start, end and the
confirmation are written to rater/runs.jsonl and logs/.

Subcommands (python -m ailabor.analysis.p2_rater ...):
  pin          sha256 and size of every pinned GGUF file, read from the local Hugging Face cache
               (symlinks resolved to blobs), with repo, revision, llama.cpp commit and server
               flags -> rater/pins.json (no download)
  verify DIR   check a snapshot directory against pins.json (sha256 of each weight file)
  serve-cmd    print the llama-server command line for a model (from pins.json)
  items        build the validation items (existing Eloundou-labelled tasks of the seeded
               held-out half of O*NET occupations, excluded from H2) -> data/interim/p2/rater/;
               prints counts only
  smoke        CPU only: the whole pipeline on a tiny fake input against a fake local
               endpoint (no model): prompts, HTTP client, parsing, modal label, checkpointing,
               determinism digest, agreement statistics
  timing       GPU: 50 seeded validation items with the real model; parse rate, truncation,
               seconds per call and the projected full run (never reads the human labels)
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
REPOS = {"Qwen3.5-122B-A10B": "unsloth/Qwen3.5-122B-A10B-GGUF",
         "gpt-oss-120b": "ggml-org/gpt-oss-120b-GGUF"}
ALIASES = {"qwen3.5": "Qwen3.5-122B-A10B", "gpt-oss": "gpt-oss-120b"}
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
# Generation keys sent to llama-server's /v1/chat/completions (llama.cpp names; top_k 0 = off).
GEN_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty",
            "max_tokens", "seed", "chat_template_kwargs", "grammar")


def llama_cpp_dir(c: dict | None = None) -> Path:
    """The program's own llama.cpp checkout (never Rocky's), config rater.llama_cpp.path."""
    return Path((c or T_cfg())["rater"]["llama_cpp"]["path"]).expanduser()


def model_name(name: str) -> str:
    return ALIASES.get(name, name)


def generation(model: str, c: dict | None = None, kind: str = "exposure") -> dict:
    """The model's fixed generation settings (config rater.generation), only the keys sent. A
    model's `exposure_grammar` (llama.cpp GBNF) is attached to the exposure wordings only (author
    decision 2026-11-08); the S4 prompt keeps its settings without it."""
    g = (c or T_cfg())["rater"]["generation"][model_name(model)]
    out = {k: g[k] for k in GEN_KEYS if k in g}
    if kind == "exposure" and g.get("exposure_grammar"):
        out["grammar"] = g["exposure_grammar"]
    return out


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
    """The label of a final answer (author decision 2026-11-07, before the run; all models and
    wordings): exactly one distinct label E0-E3 in the answer -> that label; none, or two or more
    distinct labels -> missing (counted and reported with the agreement)."""
    labs = {f"E{x}" for x in LABEL_RE.findall(text or "")}
    return labs.pop() if len(labs) == 1 else None


def n_multi_label(r: pd.DataFrame, n_prompts: int = 3) -> int:
    """Calls whose final answer holds two or more distinct labels (missing by the parse rule)."""
    return int(sum(r[f"raw_{j}"].map(lambda t: len(set(LABEL_RE.findall(t or ""))) > 1).sum()
                   for j in range(n_prompts) if f"raw_{j}" in r))


def parse_reason(text: str) -> str | None:
    m = REASON_RE.search(text or "")
    return m.group(1).lower() if m else None


# --------------------------------------------------------------------------- backend

class OpenAIBackend:
    """POST /v1/chat/completions to a local OpenAI-compatible server (llama-server). The fixed
    generation settings are sent with every call (seeded); retries transport errors only (never
    resamples a returned answer). Returns the final content, the separated reasoning text, the
    finish reason and the number of completion tokens."""

    def __init__(self, base_url: str, model: str, gen: dict, timeout: float = 7200.0,
                 retries: int = 3):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model, self.gen, self.timeout, self.retries = model, gen, timeout, retries

    def body(self, msgs: list[dict]) -> dict:
        return {"model": self.model, "messages": msgs,
                **{k: self.gen[k] for k in GEN_KEYS if k in self.gen}}

    def __call__(self, msgs: list[dict]) -> dict:
        body = json.dumps(self.body(msgs)).encode()
        err = None
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url, data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    js = json.loads(r.read())
                ch = js["choices"][0]
                return {"content": ch["message"].get("content") or "",
                        "reasoning": ch["message"].get("reasoning_content") or "",
                        "finish": ch.get("finish_reason"),
                        "n_out": (js.get("usage") or {}).get("completion_tokens")}
            except OSError as e:           # URLError, timeouts, connection resets
                err = e
                time.sleep(2 ** k)
        raise RuntimeError(f"endpoint {self.url} failed: {err}")


def answer_label(ans, parse) -> tuple[str | None, dict]:
    """Label of one call. A call cut at max_tokens (finish 'length') is missing even if its text
    parses (pre-declared 2026-11-07); so is an answer with no label."""
    if isinstance(ans, str):
        ans = {"content": ans, "reasoning": "", "finish": "stop", "n_out": None}
    lab = None if ans.get("finish") == "length" else parse(ans["content"])
    return lab, ans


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
            lab, ans = answer_label(backend(messages(pr, r.occ_title, r.text, p)), parse)
            res[f"raw_{j}"] = ans["content"]
            res[f"think_{j}"] = ans["reasoning"]
            res[f"finish_{j}"] = ans["finish"]
            res[f"ntok_{j}"] = ans["n_out"]
            res[f"label_{j}"] = lab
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
    """Modal label over the prompt wordings that gave a usable label (4.4; author decision
    2026-11-09: an item is missing only if no wording gives one; counted) and its beta score; S4:
    the single prompt's reason."""
    d = d.copy()
    if kind == "exposure":
        labs = [f"label_{j}" for j in range(n_prompts)]
        d["label"] = [sec.modal_label(list(x)) for x in d[labs].itertuples(index=False)]
        d["score"] = d.label.map(sec.BETA_SCORE)
    else:
        d["label"] = d.label_0
        d["score"] = np.nan
    return d.sort_values("item_id").reset_index(drop=True)


def digest(r: pd.DataFrame) -> str:
    return sec.ratings_digest(r[["item_id", "label"]].astype(str))


DET_COLS = ("label", "raw", "finish")


def determinism_record(first: pd.DataFrame, second: pd.DataFrame, path: Path | None) -> dict:
    """13 check 7: compare a seeded rerun with the first pass on the same items and save both
    passes' labels (item_id, pass, label per wording, raw output, finish reason, modal label) to
    `path` (parquet), so the size of any difference can be measured (fix of 2026-11-09: the
    2026-11-08 reruns kept only the digest). Returns the digest comparison, the share of items
    with the same modal label and with the same label on every wording, and the file's sha256."""
    a = first.set_index("item_id").loc[second.item_id].reset_index()
    b = second.sort_values("item_id").reset_index(drop=True)
    a = a.sort_values("item_id").reset_index(drop=True)
    wl = sorted(c for c in b if c.startswith("label_"))
    keep = ["item_id", "label"] + [c for c in b if c.split("_")[0] in DET_COLS and c != "label"]
    both = pd.concat([a[[c for c in keep if c in a]].assign(**{"pass": 1}),
                      b[[c for c in keep if c in b]].assign(**{"pass": 2})], ignore_index=True)
    same_modal = (a.label.astype(str) == b.label.astype(str)).to_numpy()
    same_all = np.all([(a[c].astype(str) == b[c].astype(str)).to_numpy() for c in wl], axis=0)
    rep = {"n": len(b), "same": digest(a) == digest(b), "n_same_modal": int(same_modal.sum()),
           "share_same_modal": float(same_modal.mean()) if len(b) else float("nan"),
           "n_same_all_wordings": int(same_all.sum()), "file": None, "sha256": None}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        both.astype({c: "string" for c in both if c not in ("pass",)}).to_parquet(path)
        rep["file"] = str(path.relative_to(io.ROOT)) if path.is_relative_to(io.ROOT) else str(path)
        rep["sha256"] = io.sha256_file(path)
    return rep


def determinism_path(out: Path | None, model: str, phase: str) -> Path:
    """Where a run's rerun labels go: beside the run's output, else under data/interim."""
    if out is not None:
        return out.with_name(out.stem + "_determinism.parquet")
    return INTERIM / f"determinism_{model}_{re.sub(r'[^A-Za-z0-9_.-]', '_', phase)}.parquet"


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

def snapshot_dir(model: str, revision: str) -> Path:
    repo = REPOS[model]
    return HF_HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def pin(c: dict | None = None, hub: Path | None = None) -> dict:
    """Pins of the rater GGUFs from the local Hugging Face cache (no download): for each model
    the repo, revision, every weight file's size and sha256 (computed from the blob the snapshot
    symlink resolves to), the llama.cpp commit and the llama-server flags of config `rater`."""
    import subprocess
    c = c or T_cfg()
    rc = c["rater"]
    hub = hub or HF_HUB
    try:
        commit = subprocess.run(["git", "-C", str(llama_cpp_dir(c)), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    out = {"pinned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "llama_cpp": {**rc["llama_cpp"], "commit_found": commit}, "models": {}}
    for name, w in rc["weights"].items():
        snap = hub / ("models--" + w["repo"].replace("/", "--")) / "snapshots" / w["revision"]
        files = {}
        for f in sorted(snap.glob(w["glob"])):
            blob = f.resolve()
            files[str(f.relative_to(snap))] = {"size": blob.stat().st_size,
                                               "sha256": io.sha256_file(blob),
                                               "blob": blob.name}
        out["models"][name] = {
            "repo": w["repo"], "revision": w["revision"], "quant": w["quant"],
            "license": w["license"], "bytes": int(sum(x["size"] for x in files.values())),
            "model_file": w["model_file"], "files": files,
            "serve": rc["serving"][name]}
    PINS.write_text(json.dumps(out, indent=1) + "\n")
    return out


def serve_cmd(model: str, port: int = 8090) -> list[str]:
    """The llama-server command for a pinned model (one model at a time; flags from pins.json)."""
    model = model_name(model)
    pins = json.loads(PINS.read_text())
    m = pins["models"][model]
    s = m["serve"]
    path = snapshot_dir(model, m["revision"]) / m["model_file"]
    return [str(llama_cpp_dir() / "build" / "bin" / "llama-server"), "-m", str(path),
            "--alias", model, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(s["n_parallel"] * s["ctx_per_slot"]), "-np", str(s["n_parallel"]),
            *[str(x) for x in s["flags"]]]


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
    gen = generation(args.model, kind=kind)
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ledger({"event": "start", "phase": phase, "model": args.model,
            "revision": pins["revision"], "served_as": args.served_name or args.model,
            "base_url": args.base_url, "n_items": len(items), "utc": start,
            "gpu_confirmed": args.gpu_confirmed, "prompts_sha256": io.sha256_file(PROMPTS),
            "pins_sha256": io.sha256_file(PINS), "generation": gen})
    be = OpenAIBackend(args.base_url, args.served_name or args.model, gen)
    t0 = time.time()
    r = rate_items(items, be, p, out=out, workers=args.workers, kind=kind)
    rep = None
    if args.determinism:
        sub = items.sample(n=min(args.determinism, len(items)), random_state=gen["seed"])
        r2 = rate_items(sub, be, p, out=None, workers=args.workers, kind=kind)
        rep = determinism_record(r[r.item_id.isin(sub.item_id)], r2,
                                 determinism_path(out, args.model, phase))
    ledger({"event": "end", "phase": phase, "model": args.model, "utc":
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0),
            "unparsed": int(r[[c for c in r if c.startswith("label_")]].isna().any(axis=1).sum()),
            "items_without_label": int(r.label.isna().sum()),
            "truncated_calls": n_truncated(r),
            "multi_label_calls": n_multi_label(r) if kind == "exposure" else None,
            "digest": digest(r), "determinism": rep})
    return r


def n_truncated(r: pd.DataFrame) -> int:
    return int(sum((r[c] == "length").sum() for c in r if c.startswith("finish_")))


def timing_items(items: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """The seeded timing sample (item_id, occ_title, text only: no human label is read)."""
    return items[["item_id", "occ_title", "text"]].sample(n=min(n, len(items)),
                                                          random_state=seed)


def timing_summary(r: pd.DataFrame, seconds: float, n_full: int, n_prompts: int = 3,
                   extra_items: int = 0) -> dict:
    """Parse rate, truncation and the projected wall time of a full run at the same
    concurrency (items x prompts calls; extra_items = the determinism rerun)."""
    labs = [f"label_{j}" for j in range(n_prompts)]
    calls = len(r) * n_prompts
    unparsed = int(r[labs].isna().to_numpy().sum())
    toks = pd.concat([r[f"ntok_{j}"] for j in range(n_prompts)]).astype(float)
    per_item = seconds / max(len(r), 1)
    return {"items": len(r), "calls": calls, "seconds": round(seconds, 1),
            "sec_per_call_wall": round(seconds / max(calls, 1), 3),
            "unparsed_calls": unparsed, "parse_fail_share": round(unparsed / max(calls, 1), 4),
            "truncated_calls": n_truncated(r), "multi_label_calls": n_multi_label(r, n_prompts),
            "items_any_wording_missing": int(r[labs].isna().any(axis=1).sum()),
            "items_without_label": int(r[labs].isna().all(axis=1).sum()),
            "completion_tokens_mean": round(float(toks.mean()), 1) if toks.notna().any() else None,
            "completion_tokens_max": int(toks.max()) if toks.notna().any() else None,
            "projected_hours": round(per_item * (n_full + extra_items) / 3600, 2)}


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
                out = json.dumps({"choices": [{"message": {"content": ans},
                                               "finish_reason": "stop"}],
                                  "usage": {"completion_tokens": 1}}).encode()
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
        be = OpenAIBackend(srv.url, "fake", generation("Qwen3.5-122B-A10B"))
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
    sc = sub.add_parser("serve-cmd")
    sc.add_argument("--model", required=True, choices=sorted(REPOS) + sorted(ALIASES))
    sc.add_argument("--port", type=int, default=8090)
    sub.add_parser("items")
    sub.add_parser("smoke")
    for name in ("timing", "validate", "rate"):
        s = sub.add_parser(name)
        if name == "rate":
            s.add_argument("--set", required=True, choices=SETS)
            s.add_argument("--kind", default="exposure", choices=["exposure", "why_human"])
        if name == "timing":
            s.add_argument("--n", type=int, default=50)
        s.add_argument("--model", required=True, choices=sorted(REPOS) + sorted(ALIASES))
        s.add_argument("--base-url", default="http://127.0.0.1:8090")
        s.add_argument("--served-name")
        s.add_argument("--workers", type=int, default=None,
                       help="concurrent requests (default: the server's n_parallel)")
        s.add_argument("--determinism", type=int, default=200)
        s.add_argument("--gpu-confirmed", default="")
    g = sub.add_parser("agreement")
    g.add_argument("--model", required=True, choices=sorted(REPOS) + sorted(ALIASES))
    a = ap.parse_args(argv)
    if getattr(a, "model", None):
        a.model = model_name(a.model)
    if getattr(a, "workers", 0) is None:
        a.workers = int(T_cfg()["rater"]["serving"][a.model]["n_parallel"])
    if a.cmd == "pin":
        r = pin()
        print(json.dumps({k: {x: v[x] for x in ("repo", "revision", "quant", "bytes")}
                          for k, v in r["models"].items()}, indent=1))
    elif a.cmd == "verify":
        print(json.dumps(verify(a.model, a.snapshot), indent=1))
    elif a.cmd == "serve-cmd":
        import shlex
        print(shlex.join(serve_cmd(a.model, a.port)))
    elif a.cmd == "items":
        d = validation_items()
        INTERIM.mkdir(parents=True, exist_ok=True)
        d.to_parquet(INTERIM / "validation_items.parquet")
        print(json.dumps({"items": len(d), "occupations": int(d.occ.nunique()),
                          "held_out_half": d.attrs["n_val_occ"],
                          "calls_per_model": 3 * len(d)}, indent=1))
    elif a.cmd == "smoke":
        print(json.dumps(smoke(), indent=1))
    elif a.cmd == "timing":
        items = pd.read_parquet(INTERIM / "validation_items.parquet",
                                columns=["item_id", "occ_title", "text"])
        sub_items = timing_items(items, a.n, generation(a.model)["seed"])
        a.determinism = 0
        t0 = time.time()
        r = _gpu_run(a, sub_items, None, "timing")
        summ = {"model": a.model, "workers": a.workers,
                **timing_summary(r, time.time() - t0, len(items),
                                 extra_items=T_cfg()["rater"]["determinism_items"])}
        INTERIM.mkdir(parents=True, exist_ok=True)
        (INTERIM / f"timing_{a.model}.json").write_text(json.dumps(summ, indent=1))
        r.to_parquet(INTERIM / f"timing_{a.model}.parquet")
        print(json.dumps(summ, indent=1))
    elif a.cmd == "validate":
        items = pd.read_parquet(INTERIM / "validation_items.parquet")
        _gpu_run(a, items[["item_id", "occ_title", "text"]],
                 INTERIM / f"validation_{a.model}.parquet", "validation")
    elif a.cmd == "agreement":
        items = pd.read_parquet(INTERIM / "validation_items.parquet")
        r = finalize(pd.read_parquet(INTERIM / f"validation_{a.model}.parquet"))
        n_missing = int(r.label.isna().sum())
        m = r.merge(items[["item_id", "human", "occ"]], on="item_id").dropna(subset=["label"])
        print(json.dumps({**sec.validation_stats(m.label, m.human, m.occ),
                          "items_missing_label": n_missing,
                          "truncated_calls": n_truncated(r),
                          "multi_label_calls": n_multi_label(r)}, indent=1))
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
