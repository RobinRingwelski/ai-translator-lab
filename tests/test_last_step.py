"""Tests for the last step: finishing the calculation at the last word with given parts."""

import importlib

import pytest
import torch

from lab import STAGES, read, tokenizer, LEAD, device

step = importlib.import_module("41_the_last_step")
QUESTION = step.KINDS["capital"][0]
WORDS = ["France", "Germany", "Italy"]


@pytest.fixture(scope="module")
def three():
    ids = torch.tensor([LEAD + tokenizer(QUESTION.format(w)).input_ids for w in WORDS], device=device)
    return step.ask(QUESTION, WORDS), read(ids)[1]


def test_with_its_own_parts_the_answer_is_untouched(three):
    q, chance = three
    for start in (0, 10, 21, STAGES - 1):
        h = step.before_thinker(q, start)
        assert torch.allclose(step.finish(h, start, q["fetched"]).exp(), chance.exp(), atol=1e-4), start
        assert torch.allclose(step.finish(h, start, q["fetched"], q["thoughts"]).exp(), chance.exp(), atol=1e-4), start


def test_with_everything_of_another_word_it_gives_that_answer(three):
    q, chance = three
    h = step.before_thinker(q, 21).roll(1, 0)
    assert torch.allclose(step.finish(h, 21, q["fetched"].roll(1, 0)).exp(), chance.roll(1, 0).exp(), atol=1e-4)


def test_the_word_is_where_we_think():
    for fact, repeat, _ in step.KINDS.values():
        for question in (fact, repeat):
            assert tokenizer.decode(tokenizer(question.format("water")).input_ids[step.WORD]) == " water"


def test_the_examples_in_front_are_never_asked():
    for fact, repeat, words in step.KINDS.values():
        assert not set(words) & set((fact + repeat).replace(".", "").split())
        assert len(set(words)) == len(words)


def test_usable_words_have_their_own_real_answer():
    words, fact, repeat = step.usable("plural")
    assert len(words) == len(fact["answer"]) == len(set(fact["answer"].tolist())) >= 15
    assert [tokenizer.decode(x) for x in repeat["answer"]] == [" " + w for w in words]
