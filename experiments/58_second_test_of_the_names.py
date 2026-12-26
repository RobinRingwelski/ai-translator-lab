"""Do the 35 names of 57 that held by themselves hold a second time? Only then they go on the page.

In 57 the names as a whole missed the bar, so nothing went on the page, although 35 of 108
cells passed alone. Those 35 were picked because they scored well, so part of that is luck.
Here each of them has to pass again. Names, scale, line and kind of test are the same as in 57.

New: the pieces. Sentences no experiment with cells has used, from the B articles (the ones who
wrote the names only saw A), and per cell only articles that its first test did not use, at
most two pieces per article. Two new judges, each name once at its own cell, once at another of the 35.

Rules, fixed before the first run (Qwen only):
  1. The group holds: right names >= 75%, >= 15 points above wrong names, 95% margin above 0.
     Not true: none goes on the page, and we stop testing these names.
  2. A cell goes on the page if it again gets >= 13 of 16 with its own name, and more than
     with the wrong one. A cell without 8 strong pieces cannot be tested and stays off.
There is no third try.

Run from the project folder:
    .venv/Scripts/python.exe experiments/58_second_test_of_the_names.py quiz|score|add
"""

import importlib
import json
import random
import sys

import torch

from which_model import SAVES

f = importlib.import_module("57_more_names_for_the_page")
m, b = f.m, f.b
SENTENCES, PER_ARTICLE = 5000, 2
KEY, BOOKS = SAVES / "quiz58_key.json", SAVES / "quiz_58"


def spread(order, article, banned, many, most=PER_ARTICLE):
    """The first `many` places in this order, none from a banned article, at most `most` from one article."""
    count, out = {}, []
    for i in order:
        a = article[i]
        if a not in banned and count.get(a, 0) < most:
            count[a] = count.get(a, 0) + 1
            out.append(i)
        if len(out) == many:
            break
    return out


def first_test():
    """{cell: the places (sentence, word) of its test in 57}, drawn again in the same way and checked against the book."""
    s, rng, out = torch.load(f.PLACE), random.Random(571), {}
    for k, (cell, sign) in enumerate(s["signs"].items()):
        mid, peak = m.scale(s["sides"][0][0][:, k] * sign)
        x, places = s["sides"][1][0][:, k] * sign, s["sides"][1][1]
        on = m.strong(x, places, mid, peak, rng, f.PIECES)
        low = x.argsort().tolist()[: len(x) // 2]
        out[cell] = [places[i] for i in on + rng.sample(low, f.PIECES)]
    book = "".join((SAVES / "quiz_57" / f"0{half}" / "book.txt").read_text(encoding="utf-8") for half in (0, 1))
    assert all(b.piece(s["rows"][1][r], j) in book for some in out.values() for r, j in some)
    return out


def unused(rows):
    """Sentences from B articles that are in none of these rows, with their article; and the article of every row."""
    old, where, out = {tuple(r) for side in rows for r in side}, {}, []
    for a, t in importlib.import_module("08_ordinary_text").sentences():
        if "<unk>" in t:
            continue
        r = b.rows_of([t])[0][:48]
        if tuple(r) in old:
            where[tuple(r)] = a
        elif a % 2 == 1 and len(r) >= 12:
            out.append((r, a))
    return out, where


def quiz():
    s, names, cells = torch.load(f.PLACE), f.all_names(), [tuple(map(int, c.split("/"))) for c in f.passed()]
    fresh, where = unused(s["rows"])
    rng = random.Random(58)
    fresh = sorted(rng.sample(fresh, SENTENCES), key=lambda t: len(t[0]))
    rows, used = [r for r, _ in fresh], first_test()
    values, places = b.over_text(rows, cells)
    article, usable = [fresh[r][1] for r, _ in places], []
    for k, cell in enumerate(cells):
        sign = s["signs"][cell]
        mid, peak = m.scale(s["sides"][0][0][:, list(s["signs"]).index(cell)] * sign)
        x, banned = values[:, k] * sign, {where[tuple(s["rows"][1][r])] for r, _ in used[cell]}
        on = spread(m.strong(x, places, mid, peak, rng, 10**9), article, banned, f.PIECES)
        low = x.argsort().tolist()[: len(x) // 2]
        off = spread(rng.sample(low, 2000), article, banned, f.PIECES)
        if len(on) == f.PIECES:
            usable.append((cell, [places[i] for i in on], [places[i] for i in off]))
        else:
            print(f"{cell}: only {len(on)} strong pieces, stays off the page: {names['{}/{}'.format(*cell)]}")
    key = {"cells": [f"{n}/{c}" for (n, c), _, _ in usable], "where": []}
    wrong, right_book = importlib.import_module("55_explain_a_prompt").swap_in_halves(len(usable), rng)
    books = [], []
    for item, k in enumerate(rng.sample(range(len(usable)), len(usable))):
        _, on, off = usable[k]
        both = [(p, 1) for p in on] + [(p, 0) for p in off]
        rng.shuffle(both)
        key["where"].append({"cell": k, "truth": [t for _, t in both], "right with": right_book[k]})
        lines = "\n".join(f"{i + 1}. {b.piece(rows[r], j)}" for i, ((r, j), _) in enumerate(both))
        for book in (0, 1):
            name = names[key["cells"][k if right_book[k] == book else wrong[k]]]
            books[book].append(f"## Item {item}\nDescription: {name}\n{lines}")
    for book in (0, 1):
        folder = BOOKS / str(book)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "book.txt").write_text("\n\n".join(books[book]), encoding="utf-8")
    KEY.write_text(json.dumps(key), encoding="utf-8")
    print(f"{len(usable)} of {len(cells)} cells can be tested, pieces from {SENTENCES} new sentences")


def marked():
    key, said = json.loads(KEY.read_text()), []
    for book in (0, 1):
        a = json.loads((BOOKS / str(book) / "answers.json").read_text())
        assert set(a) == {str(i) for i in range(len(key["where"]))}
        said.append([[int(i + 1 in a[str(item)]) for i in range(2 * f.PIECES)] for item in range(len(a))])
    return key, m.marks(key["where"], said)


def result():
    """Does the group hold, which cells hold, and the lines to print."""
    (key, marks), names = marked(), f.all_names()
    x = torch.tensor(marks, dtype=torch.double) / (2 * f.PIECES)
    gap = (x[:, 0] - x[:, 1])[torch.randint(len(x), (2000, len(x)), generator=torch.Generator().manual_seed(0))].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    right, wrong = x.mean(0).tolist()
    label = lambda v: key["cells"][v["cell"]]
    hold = [label(v) for v, (r, w) in zip(key["where"], marks) if r >= 13 and r > w]
    lines = [f"{'twice' if label(v) in hold else '  -  '} {label(v):8} {r:2}/16 (wrong name {w:2}) {names[label(v)]}" for v, (r, w) in sorted(zip(key["where"], marks), key=lambda t: -t[1][0])]
    group = right >= 0.75 and right - wrong >= 0.15 and gap[0] > 0
    lines.append(f"\nRight names {right:.1%}, wrong names {wrong:.1%} (margin of the difference {gap[0]:+.1%} to {gap[1]:+.1%})")
    lines.append(f"{len(hold)} of {len(marks)} cells pass again. Wrong names that reach 13 of 16: {sum(w >= 13 for _, w in marks)}\n-> rule 1 {'true' if group else 'NOT true'}")
    return group, hold, lines


def add():
    """Puts the cells that passed twice in the page's dictionary, with exactly the tested words."""
    group, hold, _ = result()
    assert group, "Rule 1 is not true, so nothing goes on the page."
    page = [c for c in json.loads(f.PAGE.read_text(encoding="utf-8")) if c.get("from") != 57]
    new = [{**c, "from": 57} for c in f.new_cells() if f"{c['layer']}/{c['cell']}" in hold]
    f.PAGE.write_text(json.dumps(page + new, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"{len(page)} + {len(new)} = {len(page) + len(new)} cells on the page")


if __name__ == "__main__":
    {"quiz": quiz, "score": lambda: print("\n".join(result()[2])), "add": add}[sys.argv[1]]()
