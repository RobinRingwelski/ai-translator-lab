"""Tests for looking at, and swapping, the separate parts at the last word."""

import pytest
import torch

from lab import STAGES, device, read, tokenizer
from parts import HEADS, looker_adds, read_parts, swap_parts

EVERY_LOOKER = [(layer, h) for layer in range(STAGES) for h in range(HEADS)]
EVERY_THINKER = list(range(STAGES))


@pytest.fixture(scope="module")
def two():
    ids = torch.tensor([tokenizer(f"The capital city of {c} is called").input_ids for c in ("France", "Germany")], device=device)
    held, chance = read(ids)
    return held, chance, read_parts(ids)


def test_the_parts_add_up_to_the_step(two):
    held, _, (looks, thoughts) = two
    for layer in (0, 12, 21):
        looked = sum(looker_adds(looks, layer, h) for h in range(HEADS))
        assert torch.allclose(held[:, layer, -1] + looked + thoughts[:, layer], held[:, layer + 1, -1], atol=2e-2)


def test_swapping_in_its_own_parts_changes_nothing(two):
    held, chance, (looks, thoughts) = two
    assert torch.allclose(swap_parts(held, looks, thoughts, EVERY_LOOKER, EVERY_THINKER), chance, atol=1e-3)


def test_swapping_all_parts_gives_the_other_sentence(two):
    held, chance, (looks, thoughts) = two
    result = swap_parts(held[:1], looks[1:], thoughts[1:], EVERY_LOOKER, EVERY_THINKER)
    assert torch.allclose(result, chance[1:], atol=1e-2)


def test_swapping_nothing_changes_nothing_and_leaves_no_trace(two):
    held, chance, (looks, thoughts) = two
    swap_parts(held[:1], looks[1:] * 50, thoughts[1:] * 50, EVERY_LOOKER, EVERY_THINKER)
    assert torch.allclose(swap_parts(held, looks, thoughts, [], []), chance, atol=1e-3)


def test_one_looker_is_only_that_looker(two):
    held, chance, (looks, thoughts) = two
    other = looks.clone()
    other[:, 21, 3] += 100  # spoil looker 3; swapping looker 4 must not notice
    clean = swap_parts(held, looks, thoughts, [(21, 4)], [])
    assert torch.equal(swap_parts(held, other, thoughts, [(21, 4)], []), clean)
    assert not torch.allclose(swap_parts(held, other, thoughts, [(21, 3)], []), clean, atol=1e-2)
