"""Tests for explaining one prompt with cells."""

import importlib
import random

import pytest
import torch

from lab import layers

m = importlib.import_module("55_explain_a_prompt")


@pytest.fixture(scope="module")
def seen():
    return m.look("The capital of France is")


def test_real_values_give_the_real_run_and_versions_do_not_mix(seen):
    ids, got, chance, _, _ = seen
    out = m.with_all(ids, torch.stack([got, torch.zeros_like(got), got]))
    assert torch.allclose(out[0].exp(), chance.exp(), atol=1e-3) and torch.allclose(out[2].exp(), chance.exp(), atol=1e-3)
    assert (out[1].exp() - chance.exp()).abs().max() > 0.05


def test_only_gives_back_exactly_the_chosen_cells(seen):
    got = seen[1]
    out = m.only(got, torch.zeros_like(got), [[(3, 5), (20, 7)], []])
    assert out[0][3, 5] == got[3, 5] and out[0][20, 7] == got[20, 7]
    assert (out[0] != 0).sum() <= 2 and (out[1] == 0).all()


def test_share_is_nothing_without_cells_and_everything_with_all(seen):
    ids, got, _, _, answer = seen
    everyone = [(n, c) for n in range(got.shape[0]) for c in range(got.shape[1])]
    share = m.shares(ids, got, torch.zeros_like(got), answer, [[], everyone])[0]
    assert share == pytest.approx([0, 1], abs=0.01)


def test_ranking_finds_the_cell_we_know(seen):
    """53: cell 23/119 matters most for Paris."""
    ids, got, chance, slopes, answer = seen
    usual = torch.zeros_like(got)
    usual[23, 119] = 0.7
    order, effects = m.ranked(ids, got, usual, slopes, answer, chance, many=50)
    assert (23, 119) in order[:3] and effects[23, 119] > 1
    assert len(order) == len(set(order)) == max(m.SIZES)
    sizes = [abs(effects[c]) for c in order[:50]]
    assert sizes == sorted(sizes, reverse=True)


def test_equally_active_cells_are_others_of_the_same_layers(seen):
    got = seen[1]
    cells = [(20, i) for i in got[20].abs().topk(5).indices.tolist()] + [(3, 4)]
    out = m.equally_active(got, torch.zeros_like(got), cells, random.Random(0))
    assert [n for n, _ in out] == [n for n, _ in cells]
    assert len(set(out)) == len(out) and not set(out) & set(cells)


def test_no_name_is_twice_in_a_book():
    for many in (9, 30):
        wrong, book = m.swap_in_halves(many, random.Random(1))
        assert sorted(wrong.values()) == list(range(many)) and all(a != z for a, z in wrong.items())
        for one in (0, 1):
            used = [k if book[k] == one else wrong[k] for k in range(many)]
            assert len(set(used)) == many
