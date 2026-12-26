"""Tests for the second try at naming cells."""

import importlib
import random

import pytest
import torch

from lab import layers

m = importlib.import_module("54_names_for_what_cells_do")
IDS = m.b.rows_of(["The capital of France is"])[0]


def test_strong_pieces_are_strong_and_from_different_sentences():
    x = torch.tensor([0.0] * 30 + [10.0] * 10 + [4.9, 5.1, 6.0, 6.0])
    places = [(i, 0) for i in range(41)] + [(50, 1), (51, 1), (51, 2)]
    mid, peak = m.scale(x)
    assert (mid, peak) == (0.0, 10.0)
    got = m.strong(x, places, mid, peak, random.Random(0), 99)
    assert len(got) == 12 and 40 not in got and len({places[i][0] for i in got}) == 12
    assert len(m.strong(x, places, mid, peak, random.Random(0), 8)) == 8
    assert m.strong(torch.zeros(5), places[:5], 0.0, 0.0, random.Random(0), 8) == []


def test_every_name_is_used_once_wrongly_and_never_at_its_own_cell():
    wrong, book = m.swap_names(45, random.Random(3))
    assert sorted(wrong) == sorted(wrong.values()) == list(range(45))
    assert all(k != v for k, v in wrong.items()) and sum(book) in (22, 23)


def test_marks_credit_the_right_book():
    key = [{"truth": ["A", "B"], "right with": 0}, {"truth": ["B", "B"], "right with": 1}]
    assert m.marks(key, [[["A", "B"], ["A", "A"]], [["B", "A"], ["B", "B"]]]) == [(2, 0), (2, 0)]
    with pytest.raises(AssertionError):
        m.marks(key, [[["A"], ["A", "A"]], [["B", "A"], ["B", "B"]]])


def test_effect_names_the_words_that_really_change():
    got, chance, _ = m.b.cells_at_last(IDS)
    usual = got.cpu().clone()
    usual[23, 119] = 0.7  # known from 53: without it the answer becomes a blank line
    changed, same = m.effect(IDS, [(23, 119), (5, 7)], usual)
    assert chance.argmax().item() in changed[0] and "__" in " ".join(m.b.spell(i) for i in changed[1])
    assert changed[2] > 0.1 and same[2] < 1e-3


def test_the_other_cell_adds_about_as_much_and_is_not_a_chosen_one():
    got = m.b.cells_at_last(IDS)[0]
    usual = torch.zeros_like(got).cpu()
    size = got[20].cpu().abs() * layers[20].mlp.down_proj.weight.detach().norm(dim=0).cpu()
    c = size.argsort(descending=True)[50].item()
    first = m.similar(got, usual, 20, c, {})
    second = m.similar(got, usual, 20, c, {(20, first): 1})
    assert len({c, first, second}) == 3
    assert size[first] == pytest.approx(size[c].item(), rel=0.1)
