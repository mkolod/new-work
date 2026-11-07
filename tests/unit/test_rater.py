"""Paper 2 rater (preregistration 4.4, 4.5; ailabor.analysis.p2_rater), CPU only, no model.

- the prompts file carries the rubric verbatim (the Paper 3 page's text) and three wordings;
- a chat holds only the occupation title and the task text (blind to newness);
- label parsing, the modal label and the beta score;
- the CPU smoke test against a fake local endpoint: resume from the checkpoint, determinism;
- GPU subcommands refuse without the author's confirmation; pins.json covers both models.
"""
import json
import re

import pandas as pd
import pytest

from ailabor.analysis import p2_rater as R


def test_prompts_rubric_and_wordings():
    p = R.prompts()
    assert len(p["exposure_prompts"]) == 3
    assert p["rubric"].startswith("Consider the most powerful OpenAI large language model")
    assert "E3 – Exposure given image capabilities" in p["rubric"]
    page = (R.io.ROOT / "papers/p3_worker_race/analysis/validation/rating.template.html").read_text()
    for frag in ("cannot reduce the time it takes to complete this task with equivalent quality",
                 "Searching over an organization's existing knowledge"):
        assert frag in p["rubric"] and frag in page
    assert p["generation"]["temperature"] == 0


def test_messages_are_blind():
    p = R.prompts()
    for pr in p["exposure_prompts"]:
        m = R.messages(pr, "Software Developers", "Write code.", p)
        assert m[0]["role"] == "system" and "Not today's models" in m[0]["content"]
        u = m[1]["content"]
        assert "Software Developers" in u and "Write code." in u
        assert not re.search(r"\bnew\b", u, re.IGNORECASE)


@pytest.mark.parametrize("raw,lab", [("E1", "E1"), ("Label: E2.", "E2"), ("e1", None),
                                     ("E 0", "E0"), ("none", None), ("E4", None)])
def test_parse_label(raw, lab):
    assert R.parse_label(raw) == lab


def test_finalize_modal_and_unparsed():
    d = pd.DataFrame({"item_id": ["a", "b", "c"], "label_0": ["E1", "E3", None],
                      "label_1": ["E1", "E2", "E1"], "label_2": ["E0", "E0", "E1"]})
    f = R.finalize(d)
    assert f.label.tolist()[:2] == ["E1", "E2"] and f.label.iloc[2] is None
    assert f.score.tolist()[:2] == [1.0, 0.5]


def test_smoke_cpu(tmp_path):
    r = R.smoke(out_dir=tmp_path)
    assert r["items"] == 24 and r["resumed_from"] == 12 and r["deterministic"]
    assert set(r["labels"]) <= {"E0", "E1", "E2"}
    assert set(r["why_human"]) <= {"cost", "institutions", "preferences", "presence"}


def test_gpu_guard_refuses_without_confirmation():
    with pytest.raises(SystemExit, match="gpu-confirmed"):
        R.main(["validate", "--model", "Qwen3-30B-A3B-Instruct-2507"])


def test_pins_cover_both_models():
    pins = json.loads(R.PINS.read_text())["models"]
    assert set(pins) == set(R.REPOS)
    for m in pins.values():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"])
        w = [f for f in m["files"] if f.endswith(".safetensors")]
        assert w and all(m["files"][f]["sha256"] for f in w)


def test_verify_detects_mismatch(tmp_path, monkeypatch):
    pins = {"models": {"x": {"revision": "0" * 40, "files": {
        "a.safetensors": {"sha256": R.hashlib.sha256(b"abc").hexdigest()},
        "b.safetensors": {"sha256": "0" * 64}, "README.md": {"sha256": None}}}}}
    f = tmp_path / "pins.json"
    f.write_text(json.dumps(pins))
    monkeypatch.setattr(R, "PINS", f)
    (tmp_path / "a.safetensors").write_bytes(b"abc")
    r = R.verify("x", tmp_path)
    assert r["ok"] == 1 and r["bad_or_missing"] == ["b.safetensors"]
