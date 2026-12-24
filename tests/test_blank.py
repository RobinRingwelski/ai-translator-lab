"""Tests for the tool that blanks out words inside the model."""

import pytest
import torch

from blank import handover, kept_without, kind_of_answer
from lab import STAGES, device, read, tokenizer

TEXTS = ["The capital city of France is called", "The capital city of Germany is called"]


@pytest.fixture(scope="module")
def two():
    ids = torch.tensor([tokenizer(t).input_ids for t in TEXTS], device=device)
    held, chance = read(ids)
    return held, chance, chance.argmax(-1)


def test_blanking_nothing_keeps_everything(two):
    held, chance, answer = two
    for stage in (0, 12, STAGES - 1):
        kept = kept_without(held, chance, answer, stage, [], held[:, stage])
        assert torch.allclose(kept, torch.ones(2, device=device), atol=1e-3)


def test_blanking_with_the_other_sentence_is_the_same_as_reading_it(two):
    held, chance, answer = two
    other = held.flip(0)
    kept = kept_without(held, chance, answer, 0, range(held.shape[2]), other[:, 0])
    expected = (chance.flip(0).gather(1, answer[:, None]) - chance.gather(1, answer[:, None])).exp()[:, 0]
    assert torch.allclose(kept, expected, atol=1e-3)


def test_nothing_is_changed_by_blanking(two):
    held, chance, answer = two
    before = held.clone()
    kept_without(held, chance, answer, 5, [1, 2], held.flip(0)[:, 5])
    assert torch.equal(held, before)


def test_handover_is_the_stage_from_which_the_answer_survives():
    kept = torch.tensor([[0.1, 0.9, 0.2, 0.6, 0.7], [0.8, 0.9, 1.0, 0.7, 0.9], [0.1, 0.1, 0.1, 0.1, 0.2]])
    assert handover(kept).tolist() == [3, 0, 5]  # a lucky early stage does not count; 5 = never


@pytest.mark.parametrize("text, answer, kind", [
    ("He went to", " the", "grammar"), ("He went to", " Paris", "name"), ("He was born in", " 1", "number"),
    ("He was born in", " ", "other sign"), ("He went home", ".", "other sign"), ("It was unbeliev", "able", "rest of a word"),
    ("The red house and the", " house", "repeat"), ("In Paris , near", " Paris", "repeat"), ("He ate a", " sandwich", "other word"),
    ("The cat saw the", " the", "grammar"), ("There were 12", "0", "number"), ("The houses near the", " house", "other word"),
])
def test_kinds_of_answers(text, answer, kind):
    assert kind_of_answer(text, answer) == kind
