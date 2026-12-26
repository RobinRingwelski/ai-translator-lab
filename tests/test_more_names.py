"""Tests for the page's new names (57)."""

import importlib
import random

import pytest

m = importlib.import_module("57_more_names_for_the_page")


def test_choosing_and_testing_use_different_sentences():
    assert len(set(m.CHOOSE)) == 60 and len(set(m.UNSEEN)) == 40 and not set(m.CHOOSE) & set(m.UNSEEN)


def test_questions_put_the_real_name_next_to_one_that_is_off_there():
    names = ["a", "b", "c", "a"]
    found = [(s, 2, {0}, {1, 2, 3}) for s in range(9)] + [(9, 3, {1, 2}, {0})]
    asked = m.questions(found, names, random.Random(0))
    assert sorted(q["cell"] for q in asked) == [0, 0, 0, 1, 2]  # at most 3 places per cell
    for q in asked:
        _, _, on, off = next(f for f in found if f[:2] == (q["sentence"], q["word"]))
        assert q["cell"] in on and q["other"] in off and names[q["other"]] != names[q["cell"]]
    many = m.questions([(s, 2, {0}, {1}) for s in range(400)], names, random.Random(0), most=400)
    assert 150 < sum(q["truth"] == "A" for q in many) < 250


def test_margin_draws_whole_cells():
    assert m.margin([[True] * 5] * 4) == (1.0, 1.0)
    low, high = m.margin([[True] * 20, [False] * 20])
    assert (low, high) == (0.0, 1.0)  # 40 places, but only two cells: we know almost nothing


def test_strengths_are_what_the_page_shows():
    import sys
    sys.path.insert(0, str(m.ROOT / "interface"))
    engine = importlib.import_module("engine")
    text = "She fell asleep on the"
    ids = m.b.rows_of([text])[0]
    _, _, page = engine.one_pass(ids)
    for a, x in zip(m.strengths(ids, engine.DICTIONARY), page):
        assert a == pytest.approx(x[2:], abs=0.01)
