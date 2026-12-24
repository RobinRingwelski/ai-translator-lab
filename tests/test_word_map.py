"""Tests for moving words on the map of the word list."""

import importlib

import torch

from lab import device, model, tokenizer

m = importlib.import_module("43_the_word_map")


def planted(many=12, size=64):
    g = torch.Generator().manual_seed(0)
    answers = torch.randn(many, size, generator=g)
    return answers + 0.5 * torch.randn(many, size, generator=g), answers


def after(entry, answers, move):
    return m.nearness(entry, answers) + move @ m.unit(answers - m.others(answers)).T


def test_a_planted_answer_is_the_nearest():
    assert (m.nearness(*planted()).argmax(1) == torch.arange(12)).all()


def test_away_makes_the_answer_as_near_as_the_others():
    entry, answers = planted()
    near = m.nearness(entry, answers)
    new = after(entry, answers, m.away(entry, answers))
    rest = (near.sum(1) - near.diagonal()) / 11
    assert torch.allclose(new.diagonal(), rest, atol=1e-4)


def test_towards_swaps_exactly_the_two():
    entry, answers = planted()
    near, own = m.nearness(entry, answers), torch.arange(12)
    for k in m.SHIFTS:
        new = after(entry, answers, m.towards(entry, answers, k))
        assert torch.allclose(new[own, own], near[own, own.roll(k)], atol=1e-4)
        assert torch.allclose(new[own, own.roll(k)], near[own, own], atol=1e-4)
        assert (new.argmax(1) == own.roll(k)).float().mean() > 0.8


def test_no_shorter_move_does_the_same():
    """Any direction that does not touch the two answers only makes it longer."""
    entry, answers = planted()
    move, d = m.towards(entry, answers, 1), m.unit(answers - m.others(answers))
    extra = torch.randn(64, generator=torch.Generator().manual_seed(1))
    both = torch.stack([d[0], d[11]])  # word 0 is moved towards the answer of word 11
    extra -= torch.linalg.lstsq(both.T, extra[:, None]).solution[:, 0] @ both
    assert (both @ extra).abs().max() < 1e-4
    assert abs(move[0] @ extra) < 1e-3


def test_the_word_list_is_used_at_the_start_and_at_the_end():
    assert model.model.embed_tokens.weight is model.lm_head.weight


def test_the_word_is_found_in_both_wordings():
    for kind, (fact, repeat, words) in m.s.KINDS.items():
        for question in (fact, m.PLAIN[kind]):
            got = m.usable(question, repeat, words[:8])
            table = model.lm_head.weight
            assert torch.equal(got[3][:, got[5]], table[got[1]]) and torch.equal(got[4][:, got[6]], table[got[1]])
