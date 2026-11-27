"""Paper 2 (docs/decisions.md 2026-11-16, B7): canonical current export of the title audit. Copies title_audit.json
(kept byte for byte as the superseded historical output) with every collapsed [0, 0] interval and every
implied-genuine-gradient value replaced by null plus a status string. No estimate is recomputed.
Usage: python papers/p2_new_work/analysis/postfreeze/title_audit_current.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def walk(x):
    if isinstance(x, dict):
        if isinstance(x.get("ci95"), list) and x["ci95"][0] == x["ci95"][1] == 0:
            x = {**x, "se": None, "ci95": None, "status": "interval not available: zero cell under the normal approximation"}
        return {k: walk(v) for k, v in x.items()}
    if isinstance(x, list):
        return [walk(v) for v in x]
    return x


d = walk(json.loads((HERE / "title_audit.json").read_text()))
for part in ("main", "without_unsure"):
    d[part]["implied_genuine_gradient"] = [{"s": r["s"], "gamma": r["gamma"], "beta_g": None, "lo90": None, "hi90": None,
                                             "status": "not identified: the audit cannot estimate s"} for r in d[part]["implied_genuine_gradient"]]
d["label"] = "CANONICAL CURRENT EXPORT of title_audit.json (superseded historical file kept unchanged); nulls carry their reason"
(HERE / "title_audit_current.json").write_text(json.dumps(d, indent=1))
print("wrote title_audit_current.json")
