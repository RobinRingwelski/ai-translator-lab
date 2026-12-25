"""Tests for the topic: which words count, and writing on with changed lookers."""

import importlib

import torch

from lab import STAGES, device, model, tokenizer
from parts import HEADS, read_parts

m = importlib.import_module("51_the_topic")


def test_other_forms_of_a_word_do_not_count():
    rare = {"french", "france", "japanese", "paris", "chess"}
    assert m.count(["french", "paris", "paris"], {"france"}, rare) == {"paris"}
    assert m.count(["japanese", "chess"], {"japan"}, rare) == {"chess"}
    assert m.count(["with", "paris"], set(), rare) == {"paris"}  # "with" is not rare


def test_partners_are_from_another_article_and_used_once():
    info = [(i // 3, set(), set(range(i % 7))) for i in range(60)]
    pair = m.partners(info)
    assert sorted(pair) == list(range(60)) and all(info[i][0] != info[j][0] for i, j in enumerate(pair))


def test_the_margin_covers_the_truth():
    x = torch.randn(500, generator=torch.Generator().manual_seed(1), dtype=torch.double) + 1
    low, high = m.margin(lambda w: x[w].mean(), 500)
    assert low < 1 < high and high - low < 0.25


def test_writing_on():
    rows = [tokenizer(t).input_ids for t in ("The capital city of France is called", "The capital city of Egypt is called")]
    ids = torch.tensor(rows, device=device)
    looks = read_parts(ids)[0].cpu()
    everything = [(n, h) for n in range(STAGES) for h in range(HEADS)]
    plain = m.write_on(rows, looks, [])
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=m.PIECES, do_sample=False, pad_token_id=m.START)
    assert plain == tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
    # Bringing what they bring anyway cannot change the first word, the other sentence's must
    first = lambda texts: [t.split()[0].strip(".,") for t in texts]
    assert first(m.write_on(rows, looks, everything)) == first(plain)
    assert first(m.write_on(rows, looks.flip(0), everything)) == first(plain)[::-1]
    assert m.write_on(rows, looks, []) == plain  # nothing stays hooked
