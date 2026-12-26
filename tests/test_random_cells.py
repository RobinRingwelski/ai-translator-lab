"""Tests for the random draw of cells (59). Made-up numbers only."""

import importlib
import json
import random

import pytest
import torch

m = importlib.import_module("59_random_cells")


def test_draw_takes_four_from_every_layer_and_is_fixed():
    known = [(20, c) for c in range(30)]
    cells, controls = m.draw(known)
    assert (cells, controls) == m.draw(known)
    assert len(set(cells)) == 96 and all(sum(n == k for n, _ in cells) == 4 for k in range(24))
    assert len(set(controls)) == 12 and set(controls) <= set(known) and not set(controls) & set(cells)
    assert all(0 <= c < 4864 for _, c in cells)


def test_a_random_cell_that_is_already_known_stays_in_the_draw():
    cells, _ = m.draw([(20, c) for c in range(30)])
    again, controls = m.draw([(20, c) for c in range(30)] + cells[:20])
    assert again == cells and not set(controls) & set(cells)


def test_side_is_the_one_that_reaches_furthest_from_the_middle():
    x = torch.zeros(100)
    x[:10], x[10:20] = 3.0, -5.0
    assert m.side(x) == (-1, pytest.approx(0.6))
    assert m.side(-x) == (1, pytest.approx(0.6))
    assert m.side(torch.ones(100)) == (1, 0.0)  # never moves: no side is better, and it must not crash


def test_wilson_known_answers():
    assert m.wilson(10, 20) == pytest.approx((0.299, 0.701), abs=0.001)
    low, high = m.wilson(0, 96)
    assert low == 0 and 0.03 < high < 0.05  # nothing found is not the same as nothing there


def test_share_takes_luck_off():
    assert m.share(48, 0, 96)[0] == 0.5
    assert m.share(10, 10, 96)[0] == 0  # no better than wrong names
    assert m.share(2, 10, 96)[0] == 0  # never below nothing
    rng, real, seen, inside = random.Random(0), 0.3, [], 0
    for _ in range(400):  # 30% can be named, a wrong name passes in 10%
        right = sum(rng.random() < real or rng.random() < 0.1 for _ in range(96))
        got, low, high = m.share(right, sum(rng.random() < 0.1 for _ in range(96)), 96)
        seen.append(got)
        inside += low <= real <= high
    assert sum(seen) / 400 == pytest.approx(real, abs=0.01) and inside >= 380


def test_decide_needs_the_whole_margin_and_the_worst_case():
    assert m.decide(60, 0, 0, 96, 12) == "FAR" and m.decide(59, 0, 0, 96, 12) == "BETWEEN"
    assert m.decide(15, 0, 0, 96, 12) == "WRONG PLACE" and m.decide(16, 0, 0, 96, 12) == "BETWEEN"
    assert m.decide(10, 0, 6, 96, 12) == "BETWEEN"  # six untested cells could change it
    assert m.decide(5, 0, 10, 96, 12) == "WRONG PLACE" and m.decide(6, 0, 10, 96, 12) == "BETWEEN"
    assert m.decide(60, 0, 36, 96, 12) == "FAR"  # untested cells already count as not named
    assert m.decide(10, 0, 0, 96, 7) == "NO ANSWER" and m.decide(60, 0, 0, 96, 7) == "FAR"


def test_difference_of_two_shares():
    d, low, high = m.difference(35, 108, 35, 108)
    assert d == 0 and low < -0.1 and high > 0.1
    assert m.difference(5, 96, 35, 108)[2] < 0 < m.difference(80, 96, 35, 108)[1]


def test_plain_rule_is_chosen_on_one_text_and_scored_on_another():
    on, off = [" 1984", " 12", "7"], [" the", " house", ","]
    rule = m.plain_rule(on, off)
    assert m.fits(rule, [" 5", " the", "x9"]) == [1, 0, 1]
    assert m.fits(m.plain_rule([",", "."], [" a", " cat"]), [" dog", ";"]) == [0, 1]
    assert m.fits(m.plain_rule([" Rome", " Paul"], [" a", " cat"]), [" dog", " Ann"]) == [0, 1]


def test_wrong_names_stay_in_their_own_group_and_never_meet_their_own_cell():
    wrong, book = m.swap([True] * 90 + [False] * 11, random.Random(1))
    assert sorted(wrong) == sorted(wrong.values()) == list(range(101))
    assert all(a != z and (a < 90) == (z < 90) and book[a] == book[z] for a, z in wrong.items())


def test_texts_keep_naming_and_testing_apart():
    first, extra = m.texts()
    a, z = ({tuple(r) for r in first[h] + extra[h]} for h in (0, 1))
    assert [len(x) for x in first + extra] == [2400, 2400, 8000, 8000]
    assert len(a) >= 10390 and len(z) >= 10390 and not a & z
    assert not {tuple(r) for r in extra[0] + extra[1]} & {tuple(r) for r in first[0] + first[1]}
    where = {}
    for article, t in importlib.import_module("08_ordinary_text").sentences():
        where.setdefault(tuple(m.b.rows_of([t])[0][:48]), set()).add(article % 2)
    assert all(h in where[tuple(r)] for h in (0, 1) for r in extra[h])  # A even articles, B odd ones


def test_measured_in_chunks_is_the_same_as_in_one_go(tmp_path, monkeypatch):
    rows, cells = [[1, 2] + [7 * i, 5, 3 * i] for i in range(1, 8)], [(0, 1), (4, 2)]
    monkeypatch.setattr(m, "PARTS", tmp_path / "parts")
    monkeypatch.setattr(m, "CHUNK", 3)
    monkeypatch.setattr(m.b, "over_text", made_up)
    values, places = made_up(rows, cells)
    for _ in range(2):  # the second time from the saved chunks
        got, where = m.measured("x", rows, cells)
        assert torch.equal(got, values) and where == places
    assert m.measured("x", rows, cells[:1])[0].shape[1] == 1  # other cells: saved chunks are not used


def made_up(rows, cells):
    """On at words that contain the cell's own letter; the layer decides how often that can happen."""
    places = [(r, j) for r, row in enumerate(rows) for j in range(2, len(row))]
    values = torch.zeros(len(places), len(cells))
    for i, (r, j) in enumerate(places):
        for k, (n, _) in enumerate(cells):
            if n == 0:
                values[i, k] = -4.0 * (rows[r][j] % 7 == 0)  # often on, below zero
            elif n == 1:
                values[i, k] = 4.0 * (rows[r][j] == 5000)  # only in the extra sentences often enough
            elif n >= 3:
                values[i, k] = 4.0 * (rows[r][j] % 5 == 0)
    return values, places  # layer 2 never moves


def test_the_whole_round_on_made_up_numbers(tmp_path, monkeypatch, capsys):
    rng = random.Random(4)
    plain = [i for i in range(1000, 4000) if m.b.spell(i).strip().isalpha()]  # no line breaks, which would split the pieces
    sentence = lambda: [1, 2] + rng.choices(plain, k=12)
    first = [[sentence() for _ in range(60)] for _ in range(2)]
    for half, many in zip(first, (10, 5)):
        for r in half[:many]:
            r[5] = 5000  # 10 strong sentences in A and 5 in B: too few by the lines of 57 (16 and 8)
    extra = [[sentence()[:-1] + [5000] for _ in range(40)] for _ in range(2)]
    known = {(9, c): 1 for c in range(30)}
    for name in ("PLACE", "KEY", "PARTS", "SHEETS", "BOOKS"):
        monkeypatch.setattr(m, name, tmp_path / name)
    monkeypatch.setattr(m, "texts", lambda: (first, extra))
    monkeypatch.setattr(m, "known", lambda: known)
    monkeypatch.setattr(m, "sides_in_57", lambda: (1, 1))
    monkeypatch.setattr(m.b, "over_text", made_up)
    m.collect()
    s = torch.load(m.PLACE)
    assert all(s["signs"][c] == -1 for c in s["cells"] if c[0] == 0)
    outcome = {c: s["from"][c] for c in s["cells"]}
    assert {outcome[c] for c in outcome if c[0] == 0} == {"first"}
    assert {outcome[c] for c in outcome if c[0] == 1} == {"extra"}
    assert {outcome[c] for c in outcome if c[0] == 2} == {None}  # never on: kept, not dropped

    names, text = {}, ""
    for part in range(m.NAMERS):
        folder = m.SHEETS / str(part)
        assert sorted(f.name for f in folder.iterdir()) == ["sheet.txt", "task.txt"]
        sheet = (folder / "sheet.txt").read_text(encoding="utf-8")
        text += sheet
        mine = {line.split()[2]: f"name {line.split()[2]}" for line in sheet.splitlines() if line.startswith("=== cell")}
        (folder / "names.json").write_text(json.dumps(mine), encoding="utf-8")
        names |= mine
    assert len(names) == 96 - 4 + 12 and not any(f"{n}/{c}" in text for n, c in s["cells"])

    m.quiz()
    key = json.loads(m.KEY.read_text())
    for book in (0, 1):
        items = {}
        for half in (0, 1):
            folder = m.BOOKS / f"{book}{half}"
            assert sorted(f.name for f in folder.iterdir()) == ["book.txt", "task.txt"]
            written = (folder / "book.txt").read_text(encoding="utf-8")
            mine = set()
            for item in written.split("## Item ")[1:]:
                number, description, *pieces = item.strip().split("\n")
                v = key["where"][int(number)]
                mine.add(number)
                assert (description == f"Description: {v['name']}") == (v["right with"] == book)
                if v["cell"][0] == 1:  # this one is on at piece 5000, so that is what must stand in the brackets
                    assert [f"[[{m.b.spell(5000)}]]" in p for p in pieces] == [bool(t) for t in v["truth"]]
            # a judge who is always right with the right name and says "nothing is on" with a wrong one
            answers = {i: [p + 1 for p, t in enumerate(v["truth"]) if t] if v["right with"] == book else [] for i, v in enumerate(key["where"]) if str(i) in mine}
            (folder / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
            items |= answers
        assert len(items) == len(names)
    capsys.readouterr()
    m.score()
    said = capsys.readouterr().out
    assert "92 of 96 hold" in said and "4 too rare" in said and "Controls: 12 of 12" in said and "-> FAR" in said
    assert "88 of 88" in said  # side by side with 57: only the cells its own line lets in
