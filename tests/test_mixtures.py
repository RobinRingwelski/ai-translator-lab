"""Tests for the tools of 63. Only made-up numbers and unrelated sentences: they say nothing about the finding."""

import importlib
import json
import random
import re

import pytest
import torch

m = importlib.import_module("63_mixtures_in_the_middle")
GEN = lambda seed=0: torch.Generator().manual_seed(seed)


def test_held_is_what_the_model_holds_after_that_round():
    rows = m.b.rows_of(["A small green lamp stood near the window.", "Nobody knew why."])
    got, places = m.held(rows)
    assert places == [(i, j) for i, r in enumerate(rows) for j in range(2, len(r))]
    assert len(m.model.model.layers) == m.r59.STAGES  # the model is whole again
    for i, r in enumerate(rows):
        whole = m.model.model(torch.tensor([r], device=m.device), output_hidden_states=True).hidden_states[m.STAGE][0, 2:].cpu()
        assert torch.allclose(got[[k for k, p in enumerate(places) if p[0] == i]], whole.detach(), atol=1e-3)
    assert torch.allclose(m.held(rows, lambda h: h[:, :3] * 2)[0], got[:, :3] * 2)


def planted(many=6, wide=20, n=20000, seed=0):
    """Things that are seldom on, mixed over many numbers; two numbers are huge and mean nothing."""
    source = (torch.rand(n, many, generator=GEN(seed)) < 0.03) * (3 + torch.rand(n, many, generator=GEN(seed + 1)))
    mix = torch.randn(many, wide, generator=GEN(99))
    x = source @ mix + 0.1 * torch.randn(n, wide, generator=GEN(seed + 2))
    x[:, :2] += torch.randn(n, 2, generator=GEN(seed + 3)) * 5000 + 9000
    return source, x


def test_unmix_finds_what_was_mixed_although_some_numbers_are_huge():
    source, x = planted()
    mid, w, seen = m.unmix(x, 8, seed=5)
    y = (x - mid) @ w.T
    assert torch.allclose(y.T @ y / len(y), torch.eye(8), atol=0.01)  # all equally strong, none goes with another
    alike = torch.corrcoef(torch.cat([source, y], 1).T)[:6, 6:].abs()
    assert alike.amax(1).min() > 0.9 and 0.9 < seen <= 1.001


def test_found_again_needs_the_same_reading_twice():
    _, x = planted()
    _, x2 = planted(seed=50)
    (a, w, _), (c, v, _) = m.unmix(x, 8, 1), m.unmix(x2, 8, 2)
    good, alike = m.found_again((x - a) @ w.T, (x - c) @ v.T)
    assert len(good) >= 6 and all(alike[i] >= m.SAME for i in good)
    blur = torch.randn(5000, 12, generator=GEN())
    turn = torch.linalg.qr(torch.randn(12, 12, generator=GEN(1)))[0]
    assert len(m.found_again(blur, blur @ turn)[0]) <= 1  # the same numbers, turned by chance
    twice = torch.stack([blur[:, 0], blur[:, 0] + 0.1 * blur[:, 1]], 1)
    assert m.found_again(twice, blur[:, :1])[0] == [0]  # one partner cannot serve two


def test_traits_take_the_far_side_and_measure_it_as_57_does():
    x = torch.randn(5000, 3, generator=GEN())
    x[:50, 1] -= 20
    t = m.traits(x)
    assert t["sign"][1] == -1
    for k in range(3):
        mid, peak = m.m.scale(x[:, k] * t["sign"][k])
        assert (t["mid"][k].item(), t["peak"][k].item()) == pytest.approx((mid, peak), abs=5e-3)  # with an even count the middle differs a hair
    assert t["often"][1] == pytest.approx(0.01, abs=0.002)
    assert torch.allclose(m.traits(x * 7)["high"], t["high"], atol=1e-3)


def test_the_entrance_refuses_the_place_in_the_text_and_what_is_seldom_on():
    places = [(r, j) for r in range(300) for j in range(2, 12)]
    where = torch.tensor([float(j) for _, j in places])
    noise = torch.randn(3000, generator=GEN())
    good, seldom = noise.clone(), torch.zeros(3000)
    good[::41] += 12
    seldom[:100] = 9.0  # often on, but in 10 sentences
    x = torch.stack([where + 0.1 * noise, good, seldom, torch.zeros(3000)], 1)
    share = m.by_place(x, [j for _, j in places])
    assert share[0] > 0.95 and share[1] < 0.05
    assert m.let_in(x, places)[0] == [False, True, False, False]


def test_fakes_use_the_same_ingredients_and_are_as_strong(monkeypatch):
    monkeypatch.setattr(m, "MIXTURES", 50)
    found = list(range(0, 50, 2))
    w = m.wrong_recipes(200, found, random.Random(0))
    assert torch.allclose(w.norm(dim=1), torch.ones(200)) and w[:, 1::2].abs().sum() == 0
    assert set((w != 0).sum(1).tolist()) == {4, 6, 8, 16}  # 32 does not fit in 25
    assert w.abs().max() <= 0.5 + 1e-6  # so no fake is nearly a real one


def test_nearest_takes_the_best_match_and_none_twice():
    real = {"often": torch.tensor([0.01, 0.01]), "high": torch.tensor([10.0, 10.0])}
    pool = {"often": torch.tensor([0.01, 0.01, 0.02, 0.9]), "high": torch.tensor([10.0, 10.0, 10.0, 1.0])}
    out, often, high = m.nearest(real, pool, [True, False, True, True])
    assert sorted(out) == [0, 2] and often in (1.0, pytest.approx(2.0)) and high == 1.0


def made_up_items():
    items = [{"kind": k, "what": i, "id": f"P{n:03}", "helper": n % 3} for n, (k, i) in enumerate((k, i) for k in m.KINDS for i in range(8 if k == "control" else 32))]
    return items


def test_wrong_descriptions_are_of_the_same_kind_and_once_per_book():
    items = made_up_items()
    names = {i["id"]: i["id"] for i in items}
    names |= {f"P{n:03}": "the same" for n in range(6)}
    for seed in range(30):
        wrong, book = m.swap(items, names, random.Random(seed))
        assert sorted(wrong) == sorted(wrong.values()) == list(range(104))
        for a, z in wrong.items():
            assert items[a]["kind"] == items[z]["kind"] and names[items[a]["id"]] != names[items[z]["id"]] and book[a] == book[z]


def test_above_draws_from_both_groups():
    assert m.above([1.0] * 9, [0.0]) == (1.0, 1.0, 1.0)
    average, low, high = m.above([0.0, 1.0] * 16, [0.0, 1.0] * 16)
    assert average == 0 and low < -0.2 and high > 0.2


def test_every_outcome_has_its_own_words():
    said = {m.outcome(True, d, c, k) for d in (True, False) for c in (True, False) for k in (True, False)}
    assert len(said) == 5 and m.outcome(True, True, True, True) == "CLEARLY BETTER"
    assert all(m.outcome(False, d, True, True).startswith("NO ANSWER") for d in (True, False))
    assert m.outcome(True, True, True, False).startswith("NO BETTER") and m.outcome(True, True, False, True).startswith("IN BETWEEN")


def test_helpers_are_not_told_what_the_patterns_are():
    for text in (m.NAMER, m.JUDGE):
        assert "pattern" in text and not re.search("cell|mixture|fake|control|wrong", text)


@pytest.fixture
def pretend(tmp_path, monkeypatch):
    """The whole paper trail with made-up numbers and made-up words."""
    for name, place in (("PLACE", "items.pt"), ("KEY", "key.json"), ("SHEETS", "sheets"), ("BOOKS", "books")):
        monkeypatch.setattr(m, name, tmp_path / place)
    items, rng, sides, rows = made_up_items(), random.Random(1), [], []
    for half in range(2):
        rows.append([[rng.randrange(1000, 9000) for _ in range(12)] for _ in range(400)])
        x = torch.rand(4000, len(items), generator=GEN(half))
        for c in range(len(items)):
            x[torch.randperm(4000, generator=GEN(1000 * half + c))[:200], c] += 9
        sides.append((x, [(r, j) for r in range(400) for j in range(2, 12)]))
    torch.save({"items": items, "rows": rows, "sides": sides, "article": list(range(400))}, m.PLACE)
    m.write_sheets()
    for part in range(3):
        folder = m.SHEETS / str(part)
        assert {p.name for p in folder.iterdir()} == {"task.txt", "sheet.txt"}
        text = (folder / "sheet.txt").read_text(encoding="utf-8")
        ids = re.findall(r"^=== pattern (P\d+)$", text, re.M)
        assert set(ids) == {i["id"] for i in items if i["helper"] == part} and text.count("===") == len(ids)
        assert all(0 <= int(p) <= 100 for p in re.findall(r"^ +(-?\d+)% ", text, re.M))
        (folder / "names.json").write_text(json.dumps({i: f"about {i}" for i in ids}))
    m.quiz()


@pytest.mark.parametrize("good, says", [
    (("real", "control"), "-> CLEARLY BETTER"),
    (("real",), "-> NO ANSWER"),
    (("real", "cell", "control"), "not shown to be easier to read than a cell"),
    (("real", "fake", "control"), "so it is not the search"),
    (("control",), "not shown to be better than cells or fakes"),
])
def test_the_score_finds_what_we_planted(pretend, capsys, good, says):
    key = json.loads(m.KEY.read_text())["items"]
    for book in (0, 1):
        for half in (0, 1):
            folder, out = m.BOOKS / f"{book}{half}", {}
            for n, name in re.findall(r"## Item (\d+)\nDescription: about (P\d+)", (folder / "book.txt").read_text(encoding="utf-8")):
                v = key[int(n)]
                assert (name == v["id"]) == (v["right with"] == book)
                out[n] = [i + 1 for i, t in enumerate(v["truth"]) if t] if name == v["id"] and v["kind"] in good else []
            (folder / "answers.json").write_text(json.dumps(out))
    capsys.readouterr()
    m.score()
    out = capsys.readouterr().out
    assert says in out
    assert f"real: right {'100.0%' if 'real' in good else '50.0%'}, wrong 50.0%; {32 if 'real' in good else 0} of 32 hold" in out
    assert ("a quarter or more of the cells" in out) == ("cell" in good)


def test_search_and_collect_run_from_start_to_end(tmp_path, monkeypatch, capsys):
    """Sentences put together by a rule, with loose limits: only to see that the steps fit."""
    who, what, where = ["cook", "pilot", "nurse", "farmer", "singer", "judge"], ["paints", "sells", "repairs", "hides"], ["boats", "clocks", "carpets", "lamps", "maps"]
    made = [f"The {a} {z} {c} and then goes home {n}." for n in ("late", "early") for a in who for z in what for c in where]
    random.Random(0).shuffle(made)
    rows = m.b.rows_of(made)
    monkeypatch.setattr(m, "SAVES", tmp_path)
    torch.save({"rows": [rows[:80], []]}, tmp_path / "cells_54.pt")
    monkeypatch.setattr(m, "fresh_text", lambda half, many, seed: [(r, i) for i, r in enumerate(rows[80:160] if half == 0 else rows[160:])])
    for name, x in (("FOUND", tmp_path / "f.pt"), ("PLACE", tmp_path / "p.pt"), ("SHEETS", tmp_path / "s"), ("MIXTURES", 12), ("SAME", 0.0), ("EACH", 4), ("LAYERS", (8, 15)),
                    ("NEEDED", 1), ("PLACE_LIMIT", 1.1), ("POOL", 100), ("PARTS_OF_A_FAKE", (2, 3)), ("OFTEN", 99), ("HIGH", 99)):
        monkeypatch.setattr(m, name, x)
    m.search()
    s = torch.load(m.FOUND)
    monkeypatch.setattr(m, "SAME", 0.8)
    s["again"] = list(range(12))
    torch.save(s, m.FOUND)
    m.collect()
    assert "-> rule 1 true" in capsys.readouterr().out
    s = torch.load(m.PLACE)
    assert [i["kind"] for i in s["items"]] == ["real"] * 4 + ["fake"] * 4 + ["cell"] * 4 + ["control"] * 8
    known = m.r59.known()
    f = torch.load(m.FOUND)
    for side, text in zip(s["sides"], s["rows"]):
        state, places = m.held(text)
        assert places == side[1]
        for k, item in enumerate(s["items"]):
            x = side[0][:, k]
            if k < 8:  # a mixture is one weighted sum of all 896 numbers
                mine = (state - f["mid"]) @ (s["recipes"][k] @ f["weights"])
                assert min((x - mine).abs().max(), (x + mine).abs().max()) < 0.02
            else:
                raw = m.b.over_text(text, [item["what"]])[0][:, 0]
                assert torch.allclose(x, raw * known.get(item["what"], torch.sign((x * raw).sum())), atol=1e-3)
