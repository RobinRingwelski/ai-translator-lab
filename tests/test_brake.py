"""Tests for the numbers behind experiment 35. No model needed."""

import importlib

import torch

brake = importlib.import_module("35_the_brake")


def test_odds_are_those_of_all_common_words_together():
    chance = torch.tensor([[0.2, 0.3, 0.5], [0.05, 0.05, 0.9]])
    common = torch.tensor([True, True, False])
    odds = brake.odds_of(chance.log(), common)
    assert torch.allclose(odds, torch.tensor([1.0, 0.1 / 0.9]).log(), atol=1e-5)


def test_odds_stay_finite_when_one_side_is_almost_everything():
    odds = brake.odds_of(torch.tensor([[-1e-9, -40.0]]), torch.tensor([True, False]))
    assert 39 < odds.item() < 41


def test_pairs_stand_equally_strong_and_are_used_once():
    g = torch.Generator().manual_seed(0)
    before = torch.randn(500, generator=g) * 3
    rare = torch.rand(500, generator=g) < 0.5
    pairs = brake.pairs_of(before, rare, ~rare)
    assert len(pairs) > 100 and len(pairs.unique()) == pairs.numel()
    assert rare[pairs[:, 0]].all() and not rare[pairs[:, 1]].any()
    assert (before[pairs[:, 0]] - before[pairs[:, 1]]).abs().max() <= 0.3


def made_up(always, choosing, seed=0):
    g = torch.Generator().manual_seed(seed)
    rare = torch.rand(800, generator=g) < 0.5
    before = torch.randn(800, generator=g) + rare * -0.5
    after = before - always - choosing * rare + 0.3 * torch.randn(800, generator=g)
    return before, after, rare, ~rare


def test_a_brake_that_chooses_is_told_apart_from_one_that_always_brakes():
    outcome = lambda *x: [r["true"] for r in brake.brakes_and_chooses(*made_up(*x))]
    assert outcome(0.2, 1.0) == [True, True]
    assert outcome(1.0, 0.0) == [True, False]  # always brakes
    assert outcome(0.0, 0.0) == [False, False]
    assert outcome(-2.0, 1.0) == [False, True]  # chooses, but only by pushing less
