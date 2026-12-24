"""Tests for splitting the score of an answer."""

import importlib

import torch

from lab import STAGES, device, model

m = importlib.import_module("45_split_the_score")


def planted():
    g = torch.Generator().manual_seed(0)
    d = m.unit(torch.randn(6, 40, generator=g))
    t = m.unit(d + torch.randn(6, 40, generator=g) * 0.2)  # overlaps a lot with d
    return g, d, t


def test_solving_finds_what_was_planted():
    g, d, t = planted()
    x, y = torch.randn(6, 1, generator=g), torch.randn(6, 1, generator=g)
    assert (d * t).sum(-1).min() > 0.3
    assert torch.allclose(m.solve(x * d + y * t, d, t), torch.cat([x, y], 1), atol=1e-4)


def test_what_is_only_the_answer_counts_as_no_push():
    _, d, t = planted()
    assert torch.allclose(m.solve(3 * t, d, t), torch.tensor([[0.0, 3.0]]).expand(6, 2), atol=1e-4)


def test_the_remainder_touches_neither():
    g, d, t = planted()
    own = torch.randn(6, 40, generator=g)
    xy = m.solve(own, d, t)
    left = own - xy[:, :1] * d - xy[:, 1:] * t
    assert (left * d).sum(-1).abs().max() < 1e-4 and (left * t).sum(-1).abs().max() < 1e-4


def test_steps_add_up():
    g, d, t = planted()
    steps = torch.randn(6, 9, 40, generator=g)
    assert torch.allclose(m.solve(steps, d, t).sum(1), m.solve(steps.sum(1), d, t), atol=1e-4)


def test_all_steps_together_give_the_real_scores():
    q = m.s.ask(m.PLAIN["capital"], ["France", "Germany", "Italy"])
    steps = m.steps_at_end(q)
    assert steps.shape[1] == 1 + 2 * STAGES
    chance = (steps.sum(1) @ model.lm_head.weight.T).softmax(-1)
    assert torch.allclose(chance.max(-1).values, q["sure"], atol=1e-3)
    assert torch.equal(chance.argmax(-1), q["answer"])
