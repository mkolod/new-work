"""The paper rater (preregistration 4.4, 4.5; ailabor.analysis.rater), CPU only, no model.

- the prompts file carries the rubric verbatim (the Paper 3 page's text) and three wordings;
- a chat holds only the occupation title and the task text (blind to newness);
- label parsing, the modal label and the beta score;
- the CPU smoke test against a fake local endpoint: resume from the checkpoint, determinism;
- GPU subcommands refuse without the author's confirmation; pins.json covers both models
  (GGUF sha256, sizes, revision, llama.cpp commit, server flags);
- generation settings come from config rater.generation (model-card defaults, 2026-11-07);
  a call cut at max_tokens or without a label is missing and counted; timing projection.
"""
import json
import re

import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import rater as R


def test_prompts_rubric_and_wordings():
    p = R.prompts()
    assert len(p["exposure_prompts"]) == 3
    assert p["rubric"].startswith("Consider the most powerful OpenAI large language model")
    assert "E3 – Exposure given image capabilities" in p["rubric"]
    page = (R.io.ROOT / "new_work/analysis/validation/worker_race_rating.template.html").read_text()
    for frag in ("cannot reduce the time it takes to complete this task with equivalent quality",
                 "Searching over an organization's existing knowledge"):
        assert frag in p["rubric"] and frag in page
    # prompts.yaml's own generation block (temperature 0, 8 tokens) is kept unedited but
    # superseded by config rater.generation (decision 2026-11-07)
    assert p["generation"]["temperature"] == 0


def test_generation_settings_from_config():
    q, g = R.generation("qwen3.5"), R.generation("gpt-oss")
    assert q == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 1.5, "repeat_penalty": 1.0, "max_tokens": 8,
                 "seed": 20261105, "chat_template_kwargs": {"enable_thinking": False},
                 "grammar": 'root ::= "E0" | "E1" | "E2" | "E3"'}
    assert g["temperature"] == 1.0 and g["top_p"] == 1.0 and g["top_k"] == 0
    assert g["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    assert g["max_tokens"] >= 8 * 747 and g["seed"] == q["seed"]
    c = R.T_cfg()["rater"]
    assert c["primary"] == "Qwen3.5-122B-A10B" and c["check"] == "gpt-oss-120b"
    assert set(c["models"]) == set(R.REPOS) == set(c["generation"]) == set(c["serving"])
    for m, s in c["serving"].items():
        assert s["ctx_per_slot"] >= c["generation"][m]["max_tokens"] + 2048


def test_grammar_attached_to_qwen_exposure_requests_only():
    p = R.prompts()
    q = R.OpenAIBackend("http://x", "Qwen3.5-122B-A10B", R.generation("qwen3.5"))
    g = R.OpenAIBackend("http://x", "gpt-oss-120b", R.generation("gpt-oss"))
    for pr in p["exposure_prompts"]:                       # all three wordings
        m = R.messages(pr, "Clerk", "File papers.", p)
        assert q.body(m)["grammar"] == 'root ::= "E0" | "E1" | "E2" | "E3"'
        assert q.body(m)["max_tokens"] == 8
        assert "grammar" not in g.body(m)
    assert "grammar" not in R.generation("qwen3.5", kind="why_human")
    # every string the grammar allows is a label the one-label rule accepts
    for lab in ("E0", "E1", "E2", "E3"):
        assert R.parse_label(lab) == lab


def test_truncated_or_unparsed_is_missing():
    lab, _ = R.answer_label({"content": "E1", "reasoning": "...", "finish": "length",
                             "n_out": 32768}, R.parse_label)
    assert lab is None
    lab, _ = R.answer_label({"content": "E2", "reasoning": "x", "finish": "stop", "n_out": 9},
                            R.parse_label)
    assert lab == "E2"
    assert R.answer_label("no label", R.parse_label)[0] is None

    def be(msgs):
        u = msgs[-1]["content"]
        return {"content": "E1", "reasoning": "r", "n_out": 5,
                "finish": "length" if "task 0." in u and "Label (E0" in u else "stop"}
    items = pd.DataFrame({"item_id": ["a", "b"], "occ_title": ["Clerk"] * 2,
                          "text": ["task 0.", "task 1."]})
    r = R.rate_items(items, be, R.prompts(), out=None, workers=1)
    # the truncated wording is missing; the item keeps the mode of its usable wordings (2026-11-09)
    lab_a = r.loc[0, ["label_0", "label_1", "label_2"]]
    assert lab_a.isna().sum() == 1 and r.label.tolist() == ["E1", "E1"]
    assert R.n_truncated(r) == 1
    assert r.think_0.tolist() == ["r", "r"]


def test_timing_summary_projection():
    r = pd.DataFrame({"item_id": list("abcd"), "label_0": ["E1", None, "E0", "E2"],
                      "label_1": ["E1"] * 4, "label_2": ["E1"] * 4,
                      "finish_0": ["stop", "length", "stop", "stop"], "finish_1": ["stop"] * 4,
                      "finish_2": ["stop"] * 4, "ntok_0": [10, 20, 30, 40],
                      "ntok_1": [10] * 4, "ntok_2": [10] * 4})
    t = R.timing_summary(r, seconds=40.0, n_full=100, extra_items=10)
    assert t["calls"] == 12 and t["unparsed_calls"] == 1 and t["truncated_calls"] == 1
    assert t["parse_fail_share"] == round(1 / 12, 4) and t["items_any_wording_missing"] == 1
    assert t["items_without_label"] == 0
    assert t["projected_hours"] == round(10.0 * 110 / 3600, 2)
    assert t["completion_tokens_max"] == 40


def test_timing_items_never_carry_human_labels():
    items = R.fake_items(80)
    t = R.timing_items(items, 50, 20261105)
    assert len(t) == 50 and "human" not in t and t.equals(R.timing_items(items, 50, 20261105))


def test_serve_cmd_uses_program_build_and_pins():
    cmd = R.serve_cmd("qwen3.5")
    assert cmd[0].endswith(".local/llama.cpp/build/bin/llama-server")  # repository-relative in the public config
    assert "rocky_on_jetson" not in " ".join(cmd)
    s = R.T_cfg()["rater"]["serving"]["Qwen3.5-122B-A10B"]
    assert cmd[cmd.index("-np") + 1] == str(s["n_parallel"])
    assert cmd[cmd.index("-c") + 1] == str(s["n_parallel"] * s["ctx_per_slot"])
    assert cmd[cmd.index("-m") + 1].endswith(
        "51eab4d59d53f573fb9206cb3ce613f1d0aa392b/UD-IQ4_XS/"
        "Qwen3.5-122B-A10B-UD-IQ4_XS-00001-of-00003.gguf")
    assert cmd[cmd.index("--alias") + 1] == "Qwen3.5-122B-A10B"
    g = R.serve_cmd("gpt-oss")
    gs = R.T_cfg()["rater"]["serving"]["gpt-oss-120b"]
    assert 16 <= gs["n_parallel"] <= 32 and gs["ctx_per_slot"] >= 8192
    assert g[g.index("-m") + 1].endswith("7200b74bea78b0a2964ef9f3897eefa401e890ff/"
                                         "gpt-oss-120b-MXFP4.gguf")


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


@pytest.mark.parametrize("raw,lab", [
    ("E1", "E1"), ("The label is E2. E2 fits.", "E2"),          # one distinct label, repeated
    ("E1 or E2? I choose E2.", None), ("E0, E1, E2 or E3: E1", None),   # two or more: missing
    ("E2 (not E3)", None), ("", None), (None, None)])
def test_parse_rule_one_distinct_label(raw, lab):
    assert R.parse_label(raw) == lab


def test_multi_label_calls_counted():
    r = pd.DataFrame({"raw_0": ["E1", "E1 or E2", None], "raw_1": ["E0 E0", "E3", "x"],
                      "raw_2": ["E2, not E0", "E1", "E1"]})
    assert R.n_multi_label(r) == 2


def test_finalize_modal_and_unparsed():
    # 2026-11-09 rule: mode over the usable wordings; first usable with no mode; missing only if
    # no wording gives a label
    d = pd.DataFrame({"item_id": ["a", "b", "c", "d", "e"],
                      "label_0": ["E1", "E3", None, None, None],
                      "label_1": ["E1", "E2", "E1", "E2", None],
                      "label_2": ["E0", "E0", "E1", "E0", None]})
    f = R.finalize(d)
    assert f.label.tolist()[:4] == ["E1", "E2", "E1", "E2"] and f.label.iloc[4] is None
    assert f.score.tolist()[:4] == [1.0, 0.5, 1.0, 0.5] and np.isnan(f.score.iloc[4])


def test_determinism_record_saves_labels(tmp_path):
    a = pd.DataFrame({"item_id": ["x", "y", "z"], "label_0": ["E1", "E0", None],
                      "label_1": ["E1", "E0", "E2"], "label_2": ["E1", "E2", "E2"],
                      "raw_0": ["E1", "E0", "E1 or E2"], "raw_1": ["E1", "E0", "E2"],
                      "raw_2": ["E1", "E2", "E2"], "finish_0": ["stop"] * 3,
                      "finish_1": ["stop"] * 3, "finish_2": ["stop"] * 3,
                      "think_0": ["t"] * 3, "ntok_0": [1, 1, 1]})
    b = a.copy()
    b.loc[1, ["label_0", "raw_0"]] = "E2"           # y: modal E0 -> E2
    b.loc[2, ["label_0", "raw_0"]] = "E2"           # z: same modal (E2), wording 0 differs
    a, b = R.finalize(a), R.finalize(b.iloc[::-1])
    path = tmp_path / "det.parquet"
    rep = R.determinism_record(a, b, path)
    assert rep["n"] == 3 and rep["same"] is False
    assert rep["n_same_modal"] == 2 and rep["n_same_all_wordings"] == 1
    assert rep["share_same_modal"] == pytest.approx(2 / 3) and len(rep["sha256"]) == 64
    saved = pd.read_parquet(path)
    assert len(saved) == 6 and set(saved["pass"]) == {1, 2}
    assert {"item_id", "label", "label_0", "raw_2", "finish_1"} <= set(saved.columns)
    assert "think_0" not in saved and "ntok_0" not in saved
    y2 = saved[(saved["pass"] == 2) & (saved.item_id == "y")].iloc[0]
    assert y2.label == "E2" and y2.raw_0 == "E2"
    same = R.determinism_record(a, a, None)
    assert same["same"] and same["n_same_all_wordings"] == 3 and same["file"] is None
    assert R.determinism_path(None, "gpt-oss-120b", "h2:exposure").name == \
        "determinism_gpt-oss-120b_h2_exposure.parquet"
    assert R.determinism_path(tmp_path / "v.parquet", "m", "validation").name == \
        "v_determinism.parquet"


def test_smoke_cpu(tmp_path):
    r = R.smoke(out_dir=tmp_path)
    assert r["items"] == 24 and r["resumed_from"] == 12 and r["deterministic"]
    assert set(r["labels"]) <= {"E0", "E1", "E2"}
    assert set(r["why_human"]) <= {"cost", "institutions", "preferences", "presence"}


@pytest.mark.skipif(not (R.INTERIM / "validation_items.parquet").exists(),
                    reason="needs the rater validation items (data/interim/rater/), built from raw data that is not redistributed")
def test_gpu_guard_refuses_without_confirmation():
    with pytest.raises(SystemExit, match="gpu-confirmed"):
        R.main(["validate", "--model", "qwen3.5"])
    with pytest.raises(SystemExit, match="gpu-confirmed"):
        R.main(["timing", "--model", "gpt-oss-120b"])


def test_pins_cover_both_models():
    allp = json.loads(R.PINS.read_text())
    pins, c = allp["models"], R.T_cfg()["rater"]
    assert set(pins) == set(R.REPOS)
    assert allp["llama_cpp"]["commit"] == allp["llama_cpp"]["commit_found"] == \
        c["llama_cpp"]["commit"]
    assert len(pins["Qwen3.5-122B-A10B"]["files"]) == 3
    assert len(pins["gpt-oss-120b"]["files"]) == 1
    for name, m in pins.items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"])
        assert m["revision"] == c["weights"][name]["revision"]
        assert m["repo"] == R.REPOS[name] == c["weights"][name]["repo"]
        w = [f for f in m["files"] if f.endswith(".gguf")]
        assert w and all(re.fullmatch(r"[0-9a-f]{64}", m["files"][f]["sha256"]) for f in w)
        assert m["bytes"] == sum(m["files"][f]["size"] for f in w)
        assert m["model_file"] in m["files"] and m["serve"] == c["serving"][name]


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
