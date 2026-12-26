"""Tests for the fresh test of the middle layers (62). Made-up numbers only."""

import importlib
import json
import random

import pytest
import torch

m = importlib.import_module("62_the_middle")


def test_draw_has_two_equal_groups_and_no_used_cell():
    used = {(n, c) for n in range(24) for c in range(4000)}
    cells = m.draw(used)
    assert cells == m.draw(used) and len(set(cells)) == 96 and not used & set(cells)
    assert all(sum(n == k for n, _ in cells) == (6 if 8 <= k <= 15 else 3) for k in range(24))
    assert sum(map(m.in_middle, cells)) == 48 and all(0 <= c < 4864 for _, c in cells)


def test_used_finds_cells_of_every_earlier_round():
    used = m.used()
    named = {(23, 119), (23, 961), (19, 1111), (16, 1411), (16, 4827), (20, 903), (0, 186), (22, 1222), (16, 3661), (19, 1191)}
    assert named <= used and all(0 <= n < 24 and 0 <= c < 4864 for n, c in used)
    assert len(used) < 1200  # about 1%: leaving them out hardly changes what the draw stands for


def test_59_itself_is_left_alone():
    r = importlib.import_module("59_random_cells")
    assert m.r is not r and r.PLACE.name == "cells_59.pt" and len(r.draw([(20, c) for c in range(30)])[1]) == 12
    assert all("62" in p.name for p in (m.r.PLACE, m.r.KEY, m.r.PARTS, m.r.SHEETS, m.r.BOOKS))


def test_decide_every_outcome():
    # holds in the middle, too rare in the middle, holds outside, too rare outside
    assert m.decide(3, 0, 20, 0) == (True, True, "REPEATED")
    assert m.decide(6, 0, 25, 0)[2] == "REPEATED" and m.decide(7, 0, 25, 0)[2] == "HARDER, NOT UNREADABLE"
    assert m.decide(3, 0, 5, 0) == (False, True, "BOTH LOW")
    assert m.decide(15, 0, 16, 0) == (False, False, "NOT REPEATED")
    assert m.decide(25, 0, 5, 0) == (False, False, "NOT REPEATED")  # the wrong way round is no repeat
    assert m.decide(3, 9, 20, 0)[2] != "REPEATED"  # untested middle cells could change it


def test_ranks_run_from_0_to_1_and_share_ties():
    assert m.ranks([5, 1, 3]) == [1.0, 0.0, 0.5]
    assert m.ranks([2, 2, 9]) == [0.25, 0.25, 1.0]


def test_comparable_cells_take_away_a_gap_that_comes_from_the_measure():
    rng, middle = random.Random(0), [True] * 48 + [False] * 48
    # Whether a cell holds depends on its strength alone, and the middle is weak more often.
    strength = [i / 47 * 0.6 for i in range(48)] + [i / 47 for i in range(48)]
    holds = [x > 0.5 for x in strength]
    raw, fair, alike = m.comparable([m.ranks(strength)], middle, holds)
    assert raw > 0.25 and abs(fair) < 0.05 and alike > 0.9
    # Strength has nothing to do with it: the gap stays.
    noise = [rng.random() for _ in range(96)]
    raw, fair, _ = m.comparable([m.ranks(noise)], middle, [False] * 48 + [i % 2 == 0 for i in range(48)])
    assert raw == 0.5 and fair > 0.35
    # No outer cell is like a middle one: that has to show.
    assert m.comparable([m.ranks(list(range(96)))], middle, holds)[2] < 0.5


def test_doubts_names_the_measure():
    middle = [True] * 48 + [False] * 48
    strength = [i / 47 * 0.6 for i in range(48)] + [i / 47 for i in range(48)]
    rng = random.Random(1)
    table = {"push": strength, "often": [rng.random() for _ in range(96)]}
    lines, doubt = m.doubts(table, middle, [x > 0.5 for x in strength])
    assert "push" in doubt and "often" not in doubt and len(lines) == 3


def test_measures_known_answers():
    x = torch.tensor([0.0] * 90 + [4.0] * 10)
    got = m.measures(x, 0.0, 4.0, pattern=2.0, state=16.0)
    assert got["push"] == 0.5 and got["often"] == pytest.approx(0.1)
    assert got["stands out"] == pytest.approx(4 / x.std().item())
    assert m.measures(torch.ones(5), 1.0, 1.0, 2.0, 16.0) == {"push": 0.0, "often": 0.0, "stands out": 0.0}


def test_state_sizes_are_what_goes_into_each_layer():
    rows = m.b.rows_of(["Seven small boats left the harbour before sunrise."])
    held = m.model.model(torch.tensor(rows), output_hidden_states=True, use_cache=False).hidden_states
    sizes = m.state_sizes(rows)
    assert len(sizes) == 24
    assert sizes[5] == pytest.approx(held[5][0, 2:].norm(dim=-1).median().item(), rel=1e-3)


def made_up(rows, cells):
    """Outer cells are on at pieces that 5 divides; the middle ones at 7; layer 0 works below zero, layer 8 never moves."""
    places = [(r, j) for r, row in enumerate(rows) for j in range(2, len(row))]
    piece = torch.tensor([rows[r][j] for r, j in places])
    return torch.stack([4.0 * (piece % (7 if m.in_middle(c) else 5) == 0) * (c[0] != 8) * (-1 if c[0] == 0 else 1) for c in cells], 1), places


def test_the_whole_round_on_made_up_numbers(tmp_path, monkeypatch, capsys):
    rng = random.Random(4)
    words = [i for i in range(1000, 4000) if m.b.spell(i).strip().isalpha()]
    some = lambda many: [[1, 2] + rng.choices(words, k=12) for _ in range(many)]
    first, extra = [some(60), some(60)], [some(20), some(20)]
    for name in ("PLACE", "KEY", "PARTS", "SHEETS", "BOOKS"):
        monkeypatch.setattr(m.r, name, tmp_path / name)
    monkeypatch.setattr(m, "MEASURES", tmp_path / "MEASURES")
    monkeypatch.setattr(m.r, "texts", lambda: (first, extra))
    monkeypatch.setattr(m.r, "sides_in_57", lambda: (1, 1))
    monkeypatch.setattr(m.b, "over_text", made_up)
    m.collect()
    s = torch.load(m.r.PLACE)
    assert len(s["cells"]) == 96 and not s["controls"]
    measured = torch.load(m.MEASURES)
    assert set(measured) == set(s["cells"])  # also those too rare to test
    for c, v in measured.items():  # the named side is measured, also when it is below zero
        assert v["push"] == v["often"] == 0 if c[0] == 8 else v["push"] > 0 and 0.05 < v["often"] < 0.35
    names, sheets = {}, ""
    for part in range(m.r.NAMERS):
        sheet = (m.r.SHEETS / str(part) / "sheet.txt").read_text(encoding="utf-8")
        sheets += sheet
        mine = {line.split()[2]: f"name {line.split()[2]}" for line in sheet.splitlines() if line.startswith("=== cell")}
        (m.r.SHEETS / str(part) / "names.json").write_text(json.dumps(mine), encoding="utf-8")
        names |= mine
    assert len(names) == 90 and "middle" not in sheets and "layer" not in sheets
    m.quiz()
    key = json.loads(m.r.KEY.read_text())["where"]
    for book in (0, 1):
        for half in (0, 1):
            folder, answers = m.r.BOOKS / f"{book}{half}", {}
            for item in (folder / "book.txt").read_text(encoding="utf-8").split("## Item ")[1:]:
                number, description, *_ = item.split("\n")
                v = key[int(number)]
                right = description == f"Description: {v['name']}" and not m.in_middle(v["cell"])
                answers[number] = [i + 1 for i, t in enumerate(v["truth"]) if t] if right else []
            (folder / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    capsys.readouterr()
    m.score()
    said = capsys.readouterr().out
    assert "Middle (layers 8-15): 0 of 48 hold, 6 too rare" in said and "Outer: 48 of 48 hold, 0 too rare" in said
    # Six too rare in the middle count as holding in the worst case: 6 of 48 still stays under the line.
    assert "-> REPEATED" in said
