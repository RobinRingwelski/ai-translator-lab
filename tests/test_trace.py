"""Tests for following one word through the layers."""

import importlib

import pytest
import torch

from lab import STAGES, device, hold_word, read, swapped, tokenizer

trace = importlib.import_module("39_trace_it_back")
COUNTRY = trace.COUNTRY


@pytest.fixture(scope="module")
def three():
    ids = torch.tensor([tokenizer(f"The capital city of {c} is called").input_ids for c in ("France", "Germany", "Italy")], device=device)
    return ids, *read(ids)


def test_the_country_is_where_we_think(three):
    assert [tokenizer.decode(i) for i in three[0][:, COUNTRY]] == [" France", " Germany", " Italy"]
    assert tokenizer.decode(three[0][0, trace.IS]) == " is"


def test_giving_a_word_what_it_already_had_changes_nothing(three):
    _, held, chance = three
    for start in (0, 7, STAGES - 1):
        assert torch.allclose(hold_word(held, COUNTRY, held[:, :, COUNTRY], start).exp(), chance.exp(), atol=1e-4), start


def test_giving_the_word_of_another_country_gives_its_answer(three):
    """The words before are the same, so this must be the other sentence exactly."""
    _, held, chance = three
    assert torch.allclose(hold_word(held, COUNTRY, held.roll(1, 0)[:, :, COUNTRY]).exp(), chance.roll(1, 0).exp(), atol=1e-4)


def test_holding_only_the_last_stage_is_one_swap(three):
    _, held, _ = three
    other = held.roll(1, 0)
    once = swapped(held, STAGES - 1, other[:, STAGES - 1], [COUNTRY])
    assert torch.allclose(hold_word(held, COUNTRY, other[:, :, COUNTRY], STAGES - 1).exp(), once.exp(), atol=1e-5)


def test_nothing_stays_hooked(three):
    ids, held, chance = three
    hold_word(held, COUNTRY, held.roll(1, 0)[:, :, COUNTRY])
    assert torch.allclose(read(ids)[1].exp(), chance.exp(), atol=1e-6)


def test_frozen_keeps_the_own_part_and_only_changes_its_size():
    word = torch.randn(5, STAGES, 8, generator=torch.Generator().manual_seed(0))
    usual, own = trace.others(word), word - trace.others(word)
    assert torch.allclose(trace.others(word)[0], word[1:].mean(0), atol=1e-6)
    out = trace.frozen(word, 4)
    assert torch.allclose(out[:, :5], word[:, :5], atol=1e-5)  # up to and with stage 4 nothing changed
    left = out - usual
    for s in range(5, STAGES):
        assert torch.allclose(torch.cosine_similarity(left[:, s], own[:, 4], dim=-1), torch.ones(5), atol=1e-4)
        assert torch.allclose(left[:, s].norm(dim=-1), own[:, s].norm(dim=-1), rtol=1e-3)
    assert torch.allclose((trace.frozen(word, 4, False) - usual)[:, 9], own[:, 4], atol=1e-5)
