"""Tests for the tools of 61. Only made-up numbers and unrelated sentences: they say nothing about the finding."""

import importlib
import json
import random
import re

import pytest
import torch

m = importlib.import_module("61_cells_in_combination")


def test_one_cell_alone_brings_at_most_a_third():
    side = torch.tensor([[0.0, 0, 0], [900, -50, 0], [10, 10, 0], [10, 10, 10]])
    got = m.value({"kind": "real", "cells": [0, 1, 2]}, side, [(0.0, 10.0)] * 3)
    assert got.tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert m.value({"kind": "cell", "cells": [0]}, side, None).tolist() == [0, 900, 10, 10]


def test_company_is_the_ordinary_correlation_at_the_same_places():
    rows = m.b.rows_of(["A small green lamp stood near the window.", "Nobody knew why.", "The boat left at noon and came back late."])
    values, places = m.b.over_text(rows, [(3, 7), (20, 11), (23, 100)])
    got = m.company(rows, values[:, :2])
    assert got.shape == (2, m.STAGES, m.layers[0].mlp.down_proj.in_features)
    real = torch.corrcoef(values.T)
    for i in range(2):
        for j, (n, c) in enumerate([(3, 7), (20, 11), (23, 100)]):
            assert got[i, n, c] == pytest.approx(real[i, j].item(), abs=1e-3)
    assert got.abs().max() <= 1.001


def test_trios_need_all_three_pairs_and_use_no_cell_twice():
    corr = torch.eye(8)
    for a, z, r in [(0, 2, .9), (0, 3, .8), (2, 3, .1), (0, 4, .5), (2, 4, .5), (1, 2, .9), (1, 4, .9), (1, 5, .4), (1, 6, .4), (5, 6, .4)]:
        corr[a, z] = corr[z, a] = r
    find = lambda **k: m.find_trios(**{"starts": [0, 1], "options": {0: [2, 3, 4], 1: [2, 4, 5, 6]}, "corr": corr, "fine": [True] * 8, "enough": lambda t: True, **k})
    assert find() == [(0, 2, 4), (1, 5, 6)]  # 2 and 3 do not go together; 1 loses 2 and 4 to 0
    assert find(starts=[1, 0]) == [(1, 2, 4)]
    assert find(fine=[True] * 4 + [False] + [True] * 3) == [(1, 5, 6)]
    assert find(enough=lambda t: 5 in t) == [(1, 5, 6)]


def test_fakes_are_the_same_cells_dealt_again():
    many = 9
    cost = torch.rand((many,) * 3, generator=torch.Generator().manual_seed(1))
    for i in range(many):
        cost[i, i], cost[i, :, i], cost[:, i, i] = float("inf"), float("inf"), float("inf")
    deal = m.deal_again(cost, random.Random(0), tries=5, steps=3000)
    assert all(sorted(d[side] for d in deal) == list(range(many)) for side in range(3))
    assert all(len(set(d)) == 3 for d in deal)
    assert sum(cost[d].item() for d in deal) / many < 0.25  # luck would give 0.5
    assert m.deal_again(torch.full((3, 3, 3), float("inf")), random.Random(0), tries=2, steps=50) is None


def made_up_items(many=21):
    fakes = [[3 * g, 3 * ((g + 1) % many) + 1, 3 * ((g + 2) % many) + 2] for g in range(many)]
    return m.make_items(many, fakes, random.Random(3))


def test_helpers_get_equal_shares_and_never_a_combination_with_its_own_cells():
    items = made_up_items()
    assert len({i["id"] for i in items}) == 105
    for helper in range(3):
        mine = [i for i in items if i["helper"] == helper]
        assert [sum(i["kind"] == k for i in mine) for k in ("real", "fake")] == [7, 7] and 20 <= sum(i["kind"] == "cell" for i in mine) <= 22
        assert not {i["family"] for i in mine if i["kind"] == "real"} & {i["family"] for i in mine if i["kind"] == "cell"}


def test_wrong_descriptions_are_of_the_same_kind_from_another_family_and_once_per_book():
    items = made_up_items()
    names = {i["id"]: i["id"] for i in items}
    wrong, book = m.swap(items, names, random.Random(0))
    assert sorted(wrong) == sorted(wrong.values()) == list(range(105))
    for a, z in wrong.items():
        assert items[a]["kind"] == items[z]["kind"] and not set(items[a]["cells"]) & set(items[z]["cells"])
        assert book[a] == book[z]  # so the name is right in one book and wrong in the other
    with pytest.raises(SystemExit):
        m.swap(items[:20], {i["id"]: "the same" for i in items}, random.Random(0))


def test_best_cell_is_not_chosen_by_luck():
    rng, truth = random.Random(0), [1] * 8 + [0] * 8
    good, bad = [1] * 16, [0] * 16
    assert m.best_cell([(truth, good, bad), (truth, bad, bad), (truth, bad, bad)]) == 1
    coin = lambda: [rng.randrange(2) for _ in range(16)]
    drawn = [[(truth, coin(), coin()) for _ in range(3)] for _ in range(3000)]
    assert abs(sum(map(m.best_cell, drawn)) / 3000) < 0.02  # three coins have no best one
    plain = [max(sum(r) - sum(w) for _, r, w in d) / 16 for d in drawn]
    assert sum(plain) / 3000 > 0.1  # choosing and marking on the same pieces would see one
    assert all(sum(truth[i] for i in h) == 4 and len(h) == 8 for h in m.halves(truth))


def test_every_outcome_has_its_own_words():
    assert m.outcome(True, True, True, True) == "CLEARLY BETTER"
    assert m.outcome(False, True, True, True).startswith("IN BETWEEN")
    assert m.outcome(True, True, True, False).startswith("IN BETWEEN")
    assert m.outcome(True, True, False, True).startswith("NO BETTER") and m.outcome(True, False, True, True).startswith("NO BETTER")


@pytest.fixture
def pretend(tmp_path, monkeypatch):
    """The whole paper trail with made-up numbers and made-up words."""
    for name, place in (("PLACE", "cells.pt"), ("KEY", "key.json"), ("SHEETS", "sheets"), ("BOOKS", "books")):
        monkeypatch.setattr(m, name, tmp_path / place)
    items, g, rng = made_up_items(), torch.Generator().manual_seed(0), random.Random(1)
    sides, rows = [], []
    for _ in range(2):
        rows.append([[rng.randrange(1000, 9000) for _ in range(12)] for _ in range(400)])
        x = torch.rand(4000, 63, generator=g)
        for c in range(63):
            x[torch.randperm(4000, generator=g)[:200], c] += 9
        sides.append((x, [(r, j) for r in range(400) for j in range(2, 12)]))
    scales = [m.m.scale(v) for v in sides[0][0].T]
    torch.save({"cells": [], "scales": scales, "items": items, "rows": rows, "sides": sides, "article": list(range(400))}, m.PLACE)
    m.write_sheets()
    return items


def answer(good):
    """Names, then judges who are right about every kind in `good` when the description is the item's own, else say nothing."""
    for part in range(3):
        ids = re.findall(r"=== (P\d+)", (m.SHEETS / str(part) / "sheet.txt").read_text(encoding="utf-8"))
        (m.SHEETS / str(part) / "names.json").write_text(json.dumps({i: f"about {i}" for i in ids}))
    m.quiz()
    key = json.loads(m.KEY.read_text())["items"]
    for book in (0, 1):
        for half in (0, 1):
            folder = m.BOOKS / f"{book}{half}"
            out = {}
            for n, name in re.findall(r"## Item (\d+)\nDescription: about (P\d+)", (folder / "book.txt").read_text(encoding="utf-8")):
                v = key[int(n)]
                assert (name == v["id"]) == (v["right with"] == book)
                out[n] = [i + 1 for i, t in enumerate(v["truth"]) if t] if name == v["id"] and v["kind"] in good else []
            (folder / "answers.json").write_text(json.dumps(out))


def test_folders_hold_only_what_a_helper_may_see(pretend):
    for part in range(3):
        folder = m.SHEETS / str(part)
        assert {p.name for p in folder.iterdir()} == {"task.txt", "sheet.txt"}
        text = (folder / "sheet.txt").read_text(encoding="utf-8")
        assert set(re.findall(r"^=== .*$", text, re.M)) == {f"=== {i['id']}" for i in pretend if i["helper"] == part}
        assert all(0 <= int(p) <= 100 for p in re.findall(r"^ +(-?\d+)% ", text, re.M))
        blocks = text.split("\n\n=== ")
        assert {len(re.findall(r"^ +\d+% ", b, re.M)) for b in blocks} == {19}  # 5 strongest, 11 strong, 3 off: all look alike
        for word in ("combin", "fake", "group", "single", "real"):
            assert word not in (folder / "task.txt").read_text(encoding="utf-8").lower()
    answer(())
    for half in ("00", "01", "10", "11"):
        text = (m.BOOKS / half / "task.txt").read_text(encoding="utf-8").lower()
        assert not any(w in text for w in ("combin", "fake", "group", "wrong"))


@pytest.mark.parametrize("good, says", [
    (("real",), "-> CLEARLY BETTER"),
    (("real", "fake"), "not shown to be better than fakes"),
    (("real", "cell"), "not shown to be better than their own cells"),
    ((), "not shown to be better than fakes"),
])
def test_the_score_finds_what_we_planted(pretend, capsys, good, says):
    answer(good)
    capsys.readouterr()
    m.score()
    out = capsys.readouterr().out
    assert says in out
    assert f"Hold while none of their three cells does: {21 if 'real' in good and 'cell' not in good else 0} combinations" in out


def test_collect_runs_from_start_to_end(tmp_path, monkeypatch, capsys):
    """Sentences put together by a rule and cells nobody studies, with loose limits: only to see that the steps fit."""
    who, what, where = ["cook", "pilot", "nurse", "farmer", "singer"], ["paints", "sells", "repairs", "hides"], ["boats", "clocks", "carpets", "lamps", "maps"]
    made = [f"The {a} {z} {c} and then goes home {n}." for n in ("late", "early") for a in who for z in what for c in where]
    rows = sorted(m.b.rows_of(made[::2]), key=len), sorted(m.b.rows_of(made[1::2]), key=len)
    signs = {(n, c): 1 for n in range(4, 22) for c in (17, 1234, 3999)}
    torch.save({"signs": signs, "rows": rows, "sides": [m.b.over_text(rows[0], list(signs)), None]}, tmp_path / "in.pt")
    monkeypatch.setattr(m.f, "PLACE", tmp_path / "in.pt")
    monkeypatch.setattr(m.f, "passed", lambda: ["4/17"])
    monkeypatch.setattr(m.again, "unused", lambda _: ([(r, i) for i, r in enumerate(rows[1])], {}))
    for name, x in (("PLACE", tmp_path / "out.pt"), ("SEARCH", tmp_path / "search.pt"), ("SHEETS", tmp_path / "sheets"), ("NEEDED", 2), ("SENTENCES", 90), ("FAMILIES", 9), ("LEAST", 6), ("APART", 0.6)):
        monkeypatch.setattr(m, name, x)
    m.collect()
    said, s = capsys.readouterr().out, torch.load(tmp_path / "out.pt")
    assert "-> rule 1 true" in said
    assert len({c[:2] for c in s["cells"]}) == len(s["cells"]) and (4, 17) not in {c[:2] for c in s["cells"]}
    x, places = s["sides"][0]
    corr = torch.corrcoef(torch.stack([m.strength(x[:, c], *s["scales"][c]) for c in range(x.shape[1])]))
    for item in s["items"]:
        if item["kind"] != "cell":
            a, z, c = item["cells"]
            three = [corr[a, z], corr[a, c], corr[z, c]]
            assert min(three) >= 0.199 if item["kind"] == "real" else max(map(abs, three)) <= 0.601
    raw, again_places = m.b.over_text(rows[0], [s["cells"][0][:2]])
    assert torch.allclose(raw[:, 0] * s["cells"][0][2], x[:, 0], atol=1e-3) and places == again_places
