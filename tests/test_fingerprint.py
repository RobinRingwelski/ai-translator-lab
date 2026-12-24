"""Tests for the fingerprints: how much each part helped an answer."""

import pytest
import torch

from fingerprint import agreement, carry_last, fingerprints, group, nearest, remove_each_part, replace_thinkers, steps_of
from lab import STAGES, carry_on, device, read, tokenizer
from parts import HEADS, read_parts, swap_parts

TEXTS = ["The capital city of France is called", "The capital city of Germany is called"]


@pytest.fixture(scope="module")
def two():
    ids = torch.tensor([tokenizer(t).input_ids for t in TEXTS], device=device)
    looks, thoughts = read_parts(ids)
    held, chance = read(ids)
    return ids, looks, thoughts, held, chance, chance.argmax(-1)


def test_a_part_that_does_its_usual_thing_counts_as_nothing(two):
    ids, looks, thoughts, _, _, answer = two
    print_ = fingerprints(ids[:1], looks[0], thoughts[0])[0]
    assert print_.shape == (1, STAGES * (HEADS + 1))
    assert print_.abs().max() < 1e-2


def test_estimate_matches_a_small_real_change(two):
    """For a small change the estimate must be the real change in the log-chance."""
    ids, looks, thoughts, held, chance, answer = two
    usual_looks, usual_thoughts = looks * 0.95, thoughts * 0.95
    prints = torch.cat([fingerprints(ids[[i]], usual_looks[i], usual_thoughts[i])[0] for i in range(2)])
    pick = lambda c: c.gather(1, answer[:, None])[:, 0]
    for layer, looker in [(21, 6), (23, 0)]:
        real = pick(chance) - pick(swap_parts(held, usual_looks, usual_thoughts, [(layer, looker)], []))
        assert torch.allclose(prints[:, layer * (HEADS + 1) + looker], real, atol=0.01)
    for layer in (21, 23):
        real = pick(chance) - pick(swap_parts(held, usual_looks, usual_thoughts, [], [layer]))
        assert torch.allclose(prints[:, layer * (HEADS + 1) + HEADS], real, atol=0.03)


def test_the_fast_removal_is_the_same_as_the_slow_one(two):
    ids, looks, thoughts, held, chance, answer = two
    usual_looks, usual_thoughts = looks.flip(0).mean(0), thoughts.mean(0) * 0.5
    drops, answers, _ = remove_each_part(ids, usual_looks, usual_thoughts)
    assert torch.equal(answers, answer)
    pick = lambda c: c.gather(1, answer[:, None])[:, 0]
    many = lambda x: x.expand(2, *x.shape)
    for layer in (0, 5, 12, 21, 23):
        for part in (0, 6, 13, "thinker"):
            lookers, thinkers = ([], [layer]) if part == "thinker" else ([(layer, part)], [])
            slow = pick(chance) - pick(swap_parts(held, many(usual_looks), many(usual_thoughts), lookers, thinkers))
            at = layer * (HEADS + 1) + (HEADS if part == "thinker" else part)
            assert torch.allclose(drops[:, at], slow, atol=2e-3), (layer, part)


def test_fast_replacing_of_thinkers_is_the_same_as_the_slow_one(two):
    _, _, thoughts, held, _, _ = two
    usual = thoughts.mean(0) * 0.5
    for which in ([0], [5, 6, 7, 8], [19, 20, 21, 22], [23]):
        slow = swap_parts(held, None, usual.expand(2, -1, -1), [], which)
        fast = replace_thinkers(held, usual, which)
        assert torch.allclose(fast.exp(), slow.exp(), atol=1e-4), which


def test_carrying_on_from_any_step_gives_the_untouched_answer(two):
    _, looks, thoughts, held, chance, _ = two
    steps = steps_of(held, looks, thoughts)
    assert steps.shape[1] == 2 * STAGES + 1
    for point in (0, 1, 2, 23, 30, 2 * STAGES - 1, 2 * STAGES):
        assert torch.allclose(carry_last(held, point, steps[:, point]).exp(), chance.exp(), atol=1e-4), point


def test_carrying_on_with_another_last_word_is_the_same_as_the_slow_way(two):
    _, looks, thoughts, held, _, _ = two
    steps = steps_of(held, looks, thoughts)
    for stage in (3, 12, 21):
        other = steps.flip(0)[:, 2 * stage]
        slow = held[:, stage].clone()
        slow[:, -1] = other
        assert torch.allclose(carry_last(held, 2 * stage, other).exp(), carry_on(slow, stage).exp(), atol=1e-4), stage


def test_grouping_finds_clumps_we_planted():
    g = torch.Generator().manual_seed(0)
    centres = torch.randn(4, 30, generator=g) * 4
    truth = torch.arange(400) % 4
    x = centres[truth] + torch.randn(400, 30, generator=g)
    assert agreement(nearest(x, group(x, 4)), truth) > 0.99


def test_agreement_is_1_for_the_same_groups_and_0_for_luck():
    a = torch.arange(3000) % 5
    assert agreement(a, (a + 2) % 5) == pytest.approx(1)  # other names, same groups
    mixed = a[torch.randperm(3000, generator=torch.Generator().manual_seed(0))]
    assert abs(agreement(a, mixed)) < 0.02
