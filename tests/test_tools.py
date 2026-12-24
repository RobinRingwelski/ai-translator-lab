"""Tests for our TOOLS, not for our findings.

A tool has a known right answer, so we can demand it. A finding does not: its
expectations are written in the experiment itself, before it runs.

Run from the project folder:
    .venv/Scripts/python.exe -m pytest -q
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.nn.functional import normalize

from equations import amounts, solve
from lab import STAGES, carry_on, device, language, read, record, record_stage, swapped, tokenizer, write
from sentences import NEW_ENGLISH, NEW_GERMAN, NEW_TOPICS, NEW_TOPICS_GERMAN, SENTENCES, TOPICS, TOPICS_GERMAN, about, plain, roles

ROOT = Path(__file__).resolve().parent.parent
WORD = 4  # where the country is in "The capital city of France is called"


@pytest.fixture(scope="module")
def two():
    text = "The capital city of {} is called"
    ids = torch.tensor([tokenizer(text.format(c)).input_ids for c in ("France", "Germany")], device=device)
    return ids, *read(ids)


# --- Same input, same result

def test_same_text_gives_identical_numbers(two):
    ids, held, chance = two
    again_held, again_chance = read(ids)
    assert torch.equal(held, again_held) and torch.equal(chance, again_chance)


def test_separate_starts_give_identical_numbers():
    code = ("import sys, hashlib; sys.path.insert(0, 'experiments'); from lab import record; "
            "print(hashlib.sha256(record(['The old man sat down.']).cpu().numpy().tobytes()).hexdigest())")
    torch.cuda.empty_cache()  # a second copy of the model has to fit next to ours
    runs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True) for _ in range(2)]
    assert all(r.returncode == 0 for r in runs), "\n".join(r.stderr[-1500:] for r in runs)
    assert runs[0].stdout == runs[1].stdout and len(runs[0].stdout.strip()) == 64


# --- Reading the numbers

def test_record_stage_agrees_with_record():
    assert torch.allclose(record_stage(NEW_ENGLISH, 6), record(NEW_ENGLISH)[:, 6], rtol=1e-4, atol=1e-4)


def test_company_in_the_batch_does_not_matter():
    short, long = "The cat sleeps.", "The government wants to lower taxes before the end of the year."
    alone, together = record([short])[0], record([short, long])[0]
    assert ((alone - together).norm(dim=-1) / alone.norm(dim=-1)).max() < 1e-3


def test_equal_tokens_stops_giants():
    giant = ["Only two basic airfields are licensed, and all airstrips are unlicensed."]
    assert record_stage(giant, 6).norm() > 50  # the giant is really there
    assert record_stage(giant, 6, equal=True).norm() <= 1.0001


# --- Swapping

@pytest.mark.parametrize("stage", [0, 6, 12, 18, STAGES - 1])
def test_swapping_in_its_own_numbers_changes_nothing(two, stage):
    _, held, chance = two
    assert torch.allclose(swapped(held, stage, held[:, stage], [WORD]), chance, atol=1e-3)


def test_swapping_everything_gives_the_other_sentence(two):
    _, held, chance = two
    for stage in (0, 10, 20):
        assert torch.allclose(carry_on(held[1:, stage], stage), chance[1:], atol=1e-3)


def test_swapping_the_word_at_the_start_gives_the_other_sentence(two):
    _, held, chance = two
    assert torch.allclose(swapped(held[:1], 0, held[1:, 0], [WORD]), chance[1:], atol=1e-3)


def test_swapping_does_not_damage_the_recording(two):
    _, held, _ = two
    before = held.clone()
    swapped(held[:1], 10, held[1:, 10], [WORD])
    assert torch.equal(held, before)


# --- Pushing

def test_pushing_nothing_changes_nothing():
    opening = ["The old man sat down and"]
    zero, tiny = torch.zeros(1, 896, device=device), torch.full((1, 896), 1e-6, device=device)
    assert write(opening, 6, zero, 12) == write(opening, 6, tiny, 12)


def test_a_push_does_not_leak_into_the_next_run():
    opening = ["The old man sat down and"]
    zero = torch.zeros(1, 896, device=device)
    before = write(opening, 6, zero, 12)
    write(opening, 6, torch.randn(1, 896, device=device) * 20, 12)
    assert write(opening, 6, zero, 12) == before


# --- Solving for ingredients

def planted(noise=0.02):
    """Sentences mixed from 5 ingredients we made up ourselves."""
    gen = torch.Generator().manual_seed(3)
    parts = normalize(torch.randn(5, 60, generator=gen), dim=-1)
    a = torch.rand(300, 5, generator=gen) * (torch.rand(300, 5, generator=gen) < 0.3)
    return a @ parts + noise * torch.randn(300, 60, generator=gen) / 60**0.5, parts


def test_solver_finds_ingredients_we_planted():
    x, truth = planted()
    parts, _, error = solve(x, 5, 0.01)
    match = (truth @ parts[error.argmin()].T).amax(1)
    assert match.min() > 0.95, match


def test_solver_does_not_find_them_in_scrambled_numbers():
    x, truth = planted()
    gen = torch.Generator().manual_seed(0)
    mixed = x.gather(0, torch.rand(x.shape, generator=gen).argsort(0))
    parts, _, error = solve(mixed, 5, 0.01)
    assert (truth @ parts[error.argmin()].T).amax(1).max() < 0.9


def test_solver_repeats_itself_and_amounts_are_never_negative():
    x, _ = planted()
    first, second = solve(x, 5, 0.01), solve(x, 5, 0.01)
    assert torch.equal(first[0], second[0])
    assert (amounts(x, first[0], 0.01) >= 0).all()


# --- The judges and the sentences

def test_language_judge_is_never_wrong_on_known_sentences():
    assert "German" not in map(language, plain("English") + NEW_ENGLISH)
    assert "English" not in map(language, plain("German") + NEW_GERMAN)


def test_topic_judge():
    assert about("Der Krieg dauerte lange", "war") and not about("Der Krieg dauerte lange", "food")
    assert not about("Es war einmal ein Mann", "war")


def test_sentence_lists_line_up():
    assert {len(block.splitlines()) for block in SENTENCES.values()} == {20}
    assert len(NEW_ENGLISH) == len(NEW_GERMAN) == 20
    for group in (TOPICS, TOPICS_GERMAN, NEW_TOPICS, NEW_TOPICS_GERMAN):
        assert [len(t.splitlines()) for t in group.values()] == [8] * 4
    assert [len(x) for x in roles()] == [16] * 3
    old = {t for g in (TOPICS, TOPICS_GERMAN) for b in g.values() for t in b.splitlines()} | set(plain("English") + plain("German"))
    new = {t for g in (NEW_TOPICS, NEW_TOPICS_GERMAN) for b in g.values() for t in b.splitlines()} | set(NEW_ENGLISH + NEW_GERMAN)
    assert not old & new  # nothing we test on was used for finding
