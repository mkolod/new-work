"""Paper 1 raw inputs: download every source in config/sources.yaml tagged p1. No transformations.

Run: python -m ailabor.ingest.taskcost [source ...]
"""
from __future__ import annotations

import collections
import json
import os
import sys

from ailabor.utils import io

HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
GITHUB_API = "https://api.github.com"
GITHUB_RAW = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"


def _github_headers() -> dict:
    token = os.environ.get("GITHUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def fetch_single(name: str, src: dict) -> list:
    return [io.fetch(name, src["url"], src["url"].rstrip("/").split("/")[-1]
                     if name != "zhu_panel" else "price-of-intelligence-v1.0.1.zip")]


def fetch_urls(name: str, src: dict) -> list:
    return [io.fetch(name, url, fname) for fname, url in src["urls"].items()]


def fetch_hf_files(name: str, src: dict) -> list:
    repo = src["repo"].removeprefix("huggingface.co/datasets/")
    return [io.fetch(name, HF_RESOLVE.format(repo=repo, revision=src["revision"], path=p),
                     p.split("/")[-1]) for p in src["files"]]


def fetch_litellm(name: str, src: dict) -> list:
    """Monthly snapshots: the last commit touching the file in each calendar month."""
    commits_files, page = [], 1
    while True:
        url = (f"{GITHUB_API}/repos/{src['repo']}/commits?path={src['path']}"
               f"&per_page=100&page={page}")
        f = io.fetch(name, url, f"commits_page_{page:03d}.json", headers=_github_headers())
        commits_files.append(f)
        batch = json.loads(f.read_text())
        if len(batch) < 100:
            break
        page += 1
    last_in_month: dict[str, tuple[str, str]] = collections.OrderedDict()
    for f in commits_files:
        for c in json.loads(f.read_text()):
            date = c["commit"]["committer"]["date"]
            month = date[:7]
            if month not in last_in_month or date > last_in_month[month][1]:
                last_in_month[month] = (c["sha"], date)
    out = list(commits_files)
    for month, (sha, _) in sorted(last_in_month.items()):
        out.append(io.fetch(name, GITHUB_RAW.format(repo=src["repo"], sha=sha, path=src["path"]),
                            f"snapshot_{month}_{sha[:10]}.json"))
    return out


FETCHERS = {
    "zhu_panel": fetch_single,
    "epoch_prices": fetch_urls,
    "litellm_prices": fetch_litellm,
    "openrouter_models": fetch_single,
    "vendor_pricing": fetch_urls,
    "aei_api": fetch_hf_files,
    "metr_horizons": fetch_urls,
    "epoch_benchmarks": fetch_single,
    "nhgri_seq_costs": fetch_urls,
    "owid_farmer_lafond": fetch_urls,
}


def main(names: list[str]) -> None:
    registry = {k: v for k, v in io.sources().items() if v.get("paper") == "p1"}
    for name in names or registry:
        files = FETCHERS[name](name, registry[name])
        print(f"{name}: {len(files)} file(s) in {files[-1].parent}")


if __name__ == "__main__":
    main(sys.argv[1:])
