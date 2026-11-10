"""Paper 2 post-freeze deviation 1 (2026-11-09): the robustness-6 key mixes integer placeholder
IDs (Emerging Tasks) with O*NET's text Task IDs; r6_ids stores both ID columns as text, the key can
be written to parquet, and h2_sample pairs every comparator with its new task as before."""
import numpy as np
import pandas as pd

from ailabor.analysis import p2_analysis as a
from ailabor.analysis import p2_text as T


def _k6():
    new = pd.DataFrame({"occ": ["11-1011.00", "15-1252.00"], "task_id": [-1, -2],
                        "ai_flag": [False, False], "is_new": 1, "pair_id": [np.nan, np.nan]})
    comp = pd.DataFrame({"occ": ["11-1011.00"] * 2 + ["15-1252.00"] * 2,
                         "task_id": ["21261", "21256", "21281", "2001"],
                         "ai_flag": [False] * 4, "is_new": 0, "pair_id": [-1.0, -1.0, -2.0, -2.0]})
    return pd.concat([new, comp], ignore_index=True)


def test_parquet_roundtrip(tmp_path):
    k6 = a.r6_ids(_k6())
    k6.to_parquet(tmp_path / "k.parquet")
    back = pd.read_parquet(tmp_path / "k.parquet")
    assert back.task_id.tolist() == ["-1", "-2", "21261", "21256", "21281", "2001"]


def test_pairing_unchanged():
    raw, fixed = _k6(), a.r6_ids(_k6())
    s0 = T.h2_sample(raw[raw.is_new == 1], raw[raw.is_new == 0], primary=True)
    s1 = T.h2_sample(fixed[fixed.is_new == 1], fixed[fixed.is_new == 0], primary=True)
    assert len(s0) == len(s1) == 6
    assert (s1.groupby("pair_id").size() == 3).all()


def test_text_ids_untouched():
    d = pd.DataFrame({"task_id": ["21261", "7"], "pair_id": ["5", np.nan]})
    out = a.r6_ids(d)
    assert out.task_id.tolist() == ["21261", "7"] and out.pair_id.iloc[0] == "5"
    assert pd.isna(out.pair_id.iloc[1])
