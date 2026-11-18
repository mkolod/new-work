"""Paper 2 deviation 3: the reference index's printed conventions (backslash qualifiers, See
cross-references, education and residual qualifiers) and word order do not make an ordinary
write-in "new". Simulated titles; fails on the frozen matcher."""
import pandas as pd
import pytest

from ailabor.analysis import p2_text as T

INDEX = pd.DataFrame({"title": ['Cashier\\ ns', 'Waitress See "Waiter"', 'Waiter',
                                'Nurse other specified or ns less than high school diploma',
                                'Dentist bachelors degree or higher', 'Engineer acoustical',
                                'Servicer servicing\\ any not listed See "Mechanic"', 'Mechanic'],
                      "code": ["4720", "4110", "4110", "3255", "3010", "1360", "7000", "7000"]})


@pytest.mark.parametrize("w", ["CASHIER", "Cashiers", "waitress", "Nurse", "DENTIST",
                               "acoustical engineer", "Servicer servicing"])
def test_ordinary_titles_match(w):
    assert not T.is_new_title(T.normalise_title(w), T.TitleIndex(INDEX), "exact")


@pytest.mark.parametrize("w", ["prompt engineer", "drone pilot", "cashier supervisor"])
def test_new_titles_stay_new(w):
    assert T.is_new_title(T.normalise_title(w), T.TitleIndex(INDEX), "exact")


def test_forms_only_added():
    ix = T.TitleIndex(INDEX)
    for t in INDEX.title:     # every entry as printed still matches itself
        assert not T.is_new_title(T.normalise_title(t), ix, "exact")


def test_within_code_and_counts():
    ix = T.TitleIndex(INDEX)
    assert not T.is_new_title(T.normalise_title("cashier"), ix, "within_code", code="4720")
    assert T.is_new_title(T.normalise_title("cashier"), ix, "within_code", code="4110")
    w = pd.DataFrame({"title": ["Cashier", "prompt engineer", "Waitress", ""],
                      "code": ["4720", "4720", "4110", "4110"]})
    k = T.count_new_titles(w, ix).set_index("code")
    assert k.loc["4720"].tolist() == [1, 2] and k.loc["4110"].tolist() == [0, 1]
