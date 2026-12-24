"""Tests for reading what the lookers bring as words."""

import importlib

import torch

from lab import STAGES, device, model, read, tokenizer
from parts import HEADS, looker_adds, read_parts

m = importlib.import_module("49_test_the_translator")
piece = lambda w: tokenizer(w).input_ids[0]


def test_a_planted_word_is_read():
    words = torch.tensor([piece(w) for w in (" Paris", " Berlin", " bread")], device=device)
    score = m.reading(model.lm_head.weight.detach()[words])
    assert m.hits(score, words.cpu()).all()
    assert not m.hits(score.roll(1, 0), words.cpu()).any()


def test_a_space_or_capital_does_not_matter_but_nothing_never_hits():
    score = torch.zeros(1, model.lm_head.weight.shape[0])
    score[0, piece(" Paris")] = 1
    assert m.hits(score, torch.tensor([piece("Paris")]))[0]
    score[0, piece(" ")] = 2
    assert not m.hits(score, torch.tensor([piece(" ")]))[0]


def test_new_means_not_in_the_sentence():
    row = tokenizer("The city of Paris is old and").input_ids
    assert not m.is_new(row, piece(" Paris")) and m.is_new(row, piece(" Berlin"))


def test_what_the_lookers_bring_is_what_they_add():
    ids = torch.tensor([tokenizer(t).input_ids for t in ("The capital city of France is called", "The capital city of Egypt is called")], device=device)
    looks, _ = read_parts(ids)
    lookers = [(STAGES - 3, 1), (STAGES - 4, HEADS - 1)]
    usual = looks.mean(0)
    want = sum(looker_adds(looks, n, h) - looker_adds(usual[None], n, h) for n, h in lookers)
    assert torch.allclose(m.brings(looks, usual, lookers), want, atol=1e-4)


def test_changed_sees_no_change_if_the_average_is_the_sentence_itself():
    ids = tokenizer("The capital city of France is called").input_ids
    row = torch.tensor([ids], device=device)
    looks, _ = read_parts(row)
    s = {"rows": [ids], "answer": read(row)[1].argmax(-1).cpu()}
    everything = [(n, h) for n in range(STAGES // 2, STAGES) for h in range(HEADS)]
    assert not m.changed(s, looks[0], everything).any()
    assert m.changed(s, torch.zeros_like(looks[0]), everything).any()
