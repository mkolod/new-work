"""Paper 2 text code on synthetic titles and statements (preregistration/p2_new_work.md sections
4.1-4.3 and 13 check 6): the normaliser, the matcher (exact, fuzzy, within-code, the
Autor-Chin-Salomons-Seegmiller rule, index additions), the task-diff rule, the AI-mention flag
(including "prompt" in its "timely" sense), the AI-title and COVID flags and the stratified
comparator draw. Exact recovery is the pass criterion."""
import numpy as np
import pandas as pd
import pytest

from ailabor.analysis import p2_text as T

# --------------------------------------------------------------------------- similarity

def _lcs_dp(a: str, b: str) -> int:
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            m[i][j] = m[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(m[i - 1][j],
                                                                           m[i][j - 1])
    return m[-1][-1]


def test_lcs_bitparallel_matches_dp():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = "".join(rng.choice(list("abcde "), rng.integers(0, 30)))
        b = "".join(rng.choice(list("abcde "), rng.integers(0, 30)))
        assert T._lcs_len(a, b) == _lcs_dp(a, b)


def test_token_set_ratio_hand_values():
    f = T._token_set_ratio_py
    # LCS("developer", "engineer") = 4 ("eeer"): Indel distance 9 over 18 + 17 characters
    assert f("software developer", "software engineer") == pytest.approx(100 * (1 - 9 / 35))
    assert f("fuzzy was a bear", "fuzzy fuzzy was a bear") == 100.0
    assert f("software developer analyst", "software developer") == 100.0   # subset
    assert f("nurse", "") == 0.0
    assert f("abc", "abc") == 100.0
    assert f("abc", "xyz") == 0.0


def test_token_set_ratio_matches_rapidfuzz():
    """The pure-Python reference and rapidfuzz (installed 2026-10-29) agree: word strings, random
    character strings, and processed task-like sentences."""
    from rapidfuzz import fuzz
    assert T.HAVE_RAPIDFUZZ
    rng = np.random.default_rng(1)
    words = ["data", "software", "engineer", "developer", "analyst", "nurse", "senior", "ai",
             "prepare", "reports", "for", "management", "budget"]
    for _ in range(2000):
        a = " ".join(rng.choice(words, rng.integers(0, 7)))
        b = " ".join(rng.choice(words, rng.integers(0, 7)))
        assert T._token_set_ratio_py(a, b) == pytest.approx(fuzz.token_set_ratio(a, b))
    for _ in range(2000):
        a = "".join(rng.choice(list("abcd  "), rng.integers(0, 25)))
        b = "".join(rng.choice(list("abcd  "), rng.integers(0, 25)))
        assert T._token_set_ratio_py(a, b) == pytest.approx(fuzz.token_set_ratio(a, b))
    pairs = [("Prepare budget reports for management.",
              "Prepare budget reports for senior management."),
             ("Audit vendor invoices for fraud.", "Prepare budget reports for management."),
             ("Inspect welds with ultrasonic gauges.", "Weld metal parts.")]
    for a, b in pairs:
        pa, pb = T.default_process(a), T.default_process(b)
        assert T._token_set_ratio_py(pa, pb) == pytest.approx(fuzz.token_set_ratio(pa, pb))
        assert T.token_set_ratio(pa, pb) == pytest.approx(T._token_set_ratio_py(pa, pb))


# --------------------------------------------------------------------------- normaliser

@pytest.mark.parametrize("raw,norm", [
    ("Sr. Software Dev (Remote)", "software developer"),
    ("QA Engineers", "quality assurance engineer"),
    ("Lead ML Engineer II", "machine learning engineer"),
    ("Registered Nurses", "registered nurse"),
    ("Secretaries", "secretary"),
    ("Sales", "sales"),
    ("Business Analysis", "business analysis"),
    ("Associate Professor", "professor"),
    ("Jr. Accountant 3", "accountant"),
    ("AI Trainer", "artificial intelligence trainer"),
    ("Mgr, Store Operations", "manager store operations"),
    ("Welder/Fitter", "welder fitter"),
    ("Boxes", "box"),
    ("", ""),
])
def test_normaliser(raw, norm):
    assert T.normalise_title(raw) == norm


@pytest.mark.parametrize("raw,ok", [("", False), ("same as above", False), ("Same", False),
                                    ("N/A", False), ("???", False), ("xxx", False),
                                    ("refused", False), ("nurse", True), ("Data scientist", True),
                                    (None, False), (float("nan"), False)])
def test_valid_title(raw, ok):
    assert T.valid_title(raw) is ok


# --------------------------------------------------------------------------- matching

@pytest.fixture
def index():
    return T.TitleIndex(pd.DataFrame({
        "title": ["Software Developer", "Computer Programmer", "Registered Nurse", "Welder",
                  "Data Scientist", "Software Developer"],
        "code": ["1021", "1010", "3255", "8140", "1220", "1010"]}))


def test_exact_and_within_code(index):
    n = T.normalise_title
    assert not T.is_new_title(n("Sr Software Developers"), index)               # exact match
    assert T.is_new_title(n("Prompt Engineer"), index)                           # new
    assert not T.is_new_title(n("Software Developer"), index, "within_code", code="1021")
    assert T.is_new_title(n("Registered Nurse"), index, "within_code", code="1021")
    assert not T.is_new_title(n("Registered Nurse"), index, "within_code", code="3255")


def test_fuzzy(index):
    n = T.normalise_title
    # token_set_ratio 100 (subset) -> matched under fuzzy, new under exact
    assert T.is_new_title(n("Software Developer Analyst"), index, "exact")
    assert not T.is_new_title(n("Software Developer Analyst"), index, "fuzzy")
    # "software engineer" vs "software developer" scores 74.3 < 90 -> still new
    assert T.is_new_title(n("Software Engineer"), index, "fuzzy")
    assert not T.is_new_title(n("Software Engineer"), index, "fuzzy", threshold=70)


def test_count_new_titles(index):
    w = pd.DataFrame({"title": ["Software developer", "Prompt engineer", "same as above",
                                "Contact tracer", "Welders", "AI ethicist"],
                      "code": ["1021", "1021", "1021", "3255", "8140", "1220"]})
    c = T.count_new_titles(w, index).set_index("code")
    assert c.loc["1021"].tolist() == [1, 2]
    assert c.loc["3255"].tolist() == [1, 1]
    assert c.loc["8140"].tolist() == [0, 1]
    c2 = T.count_new_titles(w, index, drop_covid=True).set_index("code")
    assert "3255" not in c2.index


def test_acss_and_additions(index):
    earlier = T.TitleIndex(pd.DataFrame({"title": ["Computer Programmer"], "code": ["1010"]}))
    n = T.normalise_title
    # closest title in 1010 is "software developer" (absent from the earlier edition) -> new work
    assert T.acss_new(n("Software Developers"), "1010", index, earlier, 50)
    # closest is "computer programmer", present earlier -> not new work
    assert not T.acss_new(n("Computer Programmers"), "1010", index, earlier, 50)
    # below the threshold -> not new work
    assert not T.acss_new(n("Welder"), "1010", index, earlier, 99)
    old = pd.DataFrame({"title": ["Welder", "Nurse"], "code": ["8140", "3255"]})
    new = pd.DataFrame({"title": ["Welder", "Nurse", "Drone pilot", "AI trainer"],
                        "code": ["8140", "3255", "9040", "8140"]})
    a = T.index_additions(new, old).set_index("code").added
    assert a.to_dict() == {"3255": 0, "8140": 1, "9040": 1}


# --------------------------------------------------------------------------- flags

@pytest.mark.parametrize("text,flag", [
    ("Use AI tools to draft reports.", True),
    ("Respond promptly to client requests.", False),
    ("Provide prompt service to customers.", False),                # "prompt" = timely
    ("Develop prompt engineering guidelines.", True),
    ("Evaluate ChatGPT outputs for accuracy.", True),
    ("Apply natural language processing to records.", True),
    ("Train a neural network for defect detection.", True),
    ("Train neural networks for defect detection.", True),           # plural (amended list)
    ("Fine-tune LLMs for customer support.", True),
    ("Evaluate large language models for bias.", True),
    ("Design chatbots for patient intake.", True),
    ("Compare GPTs on coding tasks.", True),
    ("Apply machine learning to sensor data.", True),
    ("Use generative design software.", True),
    ("Maintain ML pipelines.", True),                                # uppercase ML only
    ("Deploy models (ML/AI) to production.", True),
    ("Record ML-based volumes in mL.", True),                        # "ML" whole word present
    # negative cases
    ("Measure 5 mL of solution.", False),                            # millilitres
    ("Administer 10 ml doses.", False),
    ("Fill a 5 mL syringe.", False),
    ("Check the HTML template.", False),                             # ML inside a word
    ("Repair generators.", False),
    ("Install network cabling.", False),
    ("Study neural pathways in patients.", False),
    ("Train staff on model aircraft safety.", False),
    ("Chat with clients about bots and robots.", False),
    ("Explain the AIDS treatment plan.", False),                     # "aids" is not "ai"
    ("Annotate data sheets.", False),
])
def test_ai_mention(text, flag):
    assert T.ai_mention(text) is flag


@pytest.mark.parametrize("title,ai", [("ai trainer", True), ("prompt engineer", True),
                                      ("machine learning engineer", True), ("nurse", False),
                                      ("gpt specialist", True), ("chatbots designer", False)])
def test_ai_title(title, ai):
    assert T.ai_title(T.normalise_title(title)) is ai


def test_covid_title():
    assert T.covid_title(T.normalise_title("Contact Tracer"))
    assert T.covid_title(T.normalise_title("COVID-19 tester"))
    assert not T.covid_title(T.normalise_title("Covidien sales rep"))


# --------------------------------------------------------------------------- task diff

def _rel(rows):
    return pd.DataFrame(rows, columns=["occ", "task_id", "text", "date", "domain_source",
                                       "task_type"])


@pytest.fixture
def releases():
    r1 = _rel([
        ("A", 1, "Prepare budget reports for management.", "2019-08", "Incumbent", "Core"),
        ("A", 2, "Supervise clerical staff.", "2019-08", "Incumbent", "Core"),
        ("A", 3, "Order office supplies.", "2019-08", "Incumbent", "Supplemental"),
        ("B", 10, "Weld metal parts.", "2019-08", "Incumbent", "Core"),
    ])
    r2 = _rel([
        ("A", 1, "Prepare budget reports for management.", "2019-08", "Incumbent", "Core"),
        ("A", 2, "Supervise clerical staff.", "2019-08", "Incumbent", "Core"),
        ("A", 3, "Order office supplies.", "2019-08", "Incumbent", "Supplemental"),
        ("A", 4, "Prepare budget reports for senior management.", "2023-06", "Incumbent", "Core"),
        ("A", 5, "Review AI-generated summaries of contracts.", "2023-06", "Incumbent", "Core"),
        ("A", 6, "Audit vendor invoices for fraud.", "2023-06", "Analyst", "Core"),
        ("B", 10, "Weld metal parts.", "2019-08", "Incumbent", "Core"),
        ("B", 11, "Inspect welds with ultrasonic gauges.", "2022-12", "Incumbent", "Core"),
    ])
    return [("27.2", r1), ("29.0", r2)]


def test_update_events(releases):
    u = T.update_events(releases)
    assert sorted(u.task_id) == [4, 5, 6, 11]
    assert set(u.release) == {"29.0"} and set(u.prev_release) == {"27.2"}


def test_new_tasks(releases):
    nt = T.new_tasks(releases).set_index("task_id")
    assert not nt.loc[4, "new"]                     # near-duplicate of task 1 (ratio >= 80)
    assert nt.loc[5, "new"] and nt.loc[6, "new"] and nt.loc[11, "new"]
    assert nt.loc[5, "incumbent"] and not nt.loc[6, "incumbent"]
    assert nt.loc[5, "window"] == "post" and nt.loc[11, "window"] is None   # Dec 2022 excluded
    assert nt.loc[5, "ai_flag"] and not nt.loc[6, "ai_flag"]


@pytest.mark.parametrize("d,w", [("2016-01", "pre"), ("2022-11", "pre"), ("2022-12", None),
                                 ("2023-01", "post"), ("2026-08", "post"), ("2015-12", None)])
def test_window(d, w):
    assert T.window(d) == w


def test_comparators_stratified_and_seeded():
    prev = _rel([("A", i, f"task {i}", "2019-08", "Incumbent", "Core" if i < 7 else "Supplemental")
                 for i in range(1, 10)])                                   # 6 Core, 3 Supp
    cur = pd.concat([prev, _rel([("A", 100 + j, f"brand new duty {j}", "2024-01", "Incumbent",
                                  "Core") for j in range(3)])])
    rels = [("28.0", prev), ("29.0", cur)]
    nt = T.new_tasks(rels)
    new = nt[nt.new]
    c1 = T.draw_comparators(new, rels, seed=5)
    c2 = T.draw_comparators(new, rels, seed=5)
    assert c1.task_id.tolist() == c2.task_id.tolist()                      # seeded
    assert len(c1) == 6
    assert (c1.task_type == "Core").sum() == 4 and (c1.task_type == "Supplemental").sum() == 2
    assert c1.task_id.is_unique                                            # without replacement
    assert sorted(c1.pair_id.value_counts().tolist()) == [2, 2, 2]
    assert set(c1.occ) == {"A"} and set(c1.task_id) <= set(range(1, 10))


def test_h2_sample_primary_drops_flagged():
    new = pd.DataFrame({"task_id": [1, 2], "occ": ["A", "A"], "ai_flag": [False, True]})
    comp = pd.DataFrame({"task_id": [10, 11, 12, 13], "occ": ["A"] * 4, "pair_id": [1, 1, 2, 2],
                         "ai_flag": [False, True, False, False]})
    p = T.h2_sample(new, comp, primary=True)
    assert sorted(p.task_id) == [1, 10]
    a = T.h2_sample(new, comp, primary=False)
    assert sorted(a.task_id) == [1, 2, 10, 11, 12, 13]
    assert a.is_new.sum() == 2
