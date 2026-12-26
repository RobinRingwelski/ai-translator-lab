"""Of ALL small cells, how many can be given a description that holds?

So far we named cells that were picked because they help in some sentence. Here the draw
decides: 4 cells from each of the 24 layers, 96 of the 116,736, seed 59. Every cell had the
same chance to be drawn, so the share among these 96 is an estimate for all of them.

  collect  writes the sheets for the namers from articles A (the texts of 57).
           Which side: a cell can be on above or below its middle. We name the side whose ten
           strongest places reach furthest from the middle, in A. A name for the weaker side
           is not looked for. We report how many cells reach nearly as far on both sides.
           Seldom on: 57 dropped cells that are strongly on (at least half their peak) in fewer
           than 16 of its 2400 sentences. Here they get 8000 extra sentences of the same kind of
           articles, with the same line. Still under 16: "too rare to test". These stay in the 96.
           Controls: 12 cells whose names passed twice (57, 58) go through the same mill,
           unmarked, and get new names. They show whether this round can find a name that is there.
  quiz     as in 57: 8 pieces from articles B where the cell is on, 8 from its lowest half, own
           name in one book, another cell's name in the other. Fewer than 8 in the texts of
           57: the 8000 extra sentences of B are used too. Still fewer: "too rare to test".
  score    marks them. A cell HOLDS as in 57: own name >= 13 of 16, and more than the wrong name.

Luck: q = the share of the cells where a WRONG name reaches 13 of 16. The corrected share is
(holds - q) / (1 - q). Its 95% margin takes the low end of the one with the high end of the other,
so it is rather too wide than too narrow. Divided by all 96, also those too rare to test.

Rules, fixed before the first run (Qwen only):
  1. Controls: >= 8 of the 12 hold. If not, a low share says nothing: the round itself failed.
  2. How far single cells can take us, by the whole margin and not by the estimate alone:
     FAR          the low end is above 50%, with cells too rare to test counted as not nameable.
                  Naming single cells is worth going on with, at a larger scale.
     WRONG PLACE  the high end is below 25%, even if every cell too rare to test counts as
                  holding, and rule 1 is true. At most one in four says something by itself in
                  this way: put the effort into combinations.
     BETWEEN      everything else. Single cells are a part of the answer: name what is easy,
                  and start on combinations as well.
     NO ANSWER    it would be WRONG PLACE, but rule 1 is not true.
     With 96 cells and no luck: 60 or more is FAR; 15 or fewer is WRONG PLACE if none is too rare
     to test, 5 or fewer if ten are.
  3. Side by side with 57 (35 of 108): only random cells that 57 would have let in, its texts
     only, fewer than 8 pieces in B = failed. The picked cells were easier (or harder) to name if
     the 95% margin of the difference leaves 0 out. If not: we cannot tell. Differences under
     about 13 points will not show.
Also reported, no rule: the group as in rule 1 of 57; per third of the layers; and how many of the
cells that hold are caught just as well (>= 13 of 16) by a plain rule such as "a number" or "starts
with a capital", which the computer picks on A. Such a name is true, but says little.

What this cannot show: that a cell without a name has no meaning (perhaps we did not find it,
or it only has one together with others); what a cell does to an answer; anything about lookers
or other AIs; and it is one test, while the names on the page passed two. All helpers are Claude.

Run from the project folder:
    .venv/Scripts/python.exe experiments/59_random_cells.py collect|quiz|score
"""

import importlib
import json
import random
import sys

import torch

from lab import STAGES, layers
from which_model import SAVES

f = importlib.import_module("57_more_names_for_the_page")
m, b = f.m, f.b
PER_LAYER, CONTROLS, EXTRA, NAMERS, CHUNK = 4, 12, 8000, 3, 2000
LINE, CONTROLS_NEEDED = 13, 8  # of 16 pieces, of 12 controls
IN_57 = 35, 108  # cells that held, of the cells it let in
PLACE, KEY, PARTS = SAVES / "cells_59.pt", SAVES / "quiz59_key.json", SAVES / "parts_59"
SHEETS, BOOKS = SAVES / "sheets_59", SAVES / "quiz_59"

NAMER = """sheet.txt shows, for a number of cells inside an AI, pieces of text. Look only at the files in this folder.
A cell is judged at one piece of text at a time: the one between [[ ]]. What comes before it is context,
and the AI has not seen what comes after. The percentage says how strongly the cell is on there. Near 0% is
off; the last three pieces of every cell are examples of that.
Describe for every cell WHEN it is on, in at most 10 words. Someone else, who sees only your words, must be able to
tell in new texts where the cell is on and where it is off. So say what the pieces that are on have in
common and the others do not: the word itself, its kind, what came before, or the subject. As precise as the
pieces allow, not narrower. Always give your best guess, also when you see no pattern.
Write names.json in this folder: {"cell number": "description", ...}, with every cell on the sheet. Do it by reading, not with a script.
"""
JUDGE = """book.txt has items. Look only at the files in this folder. Every item has a description of when a cell inside an AI is on,
and 16 pieces of text. The cell is judged at the piece between [[ ]]; what comes before it is context.
Decide for each of the 16 whether the cell is on there, going by the description alone. Any number can be on, also none.
Some descriptions may fit badly. Do not guess at another rule from the pieces: use the description as it is.
Write answers.json in this folder: {"item number": [the numbers of the pieces that are on], ...}, with every item, an
empty list if none. Do it by reading, not with a script.
"""

SMALL = set("the a an of to in on at by for from with and or but as that which who it its he she his her they their is was were are be been had has have not this".split())
PLAIN = {
    "a number": lambda t: any(c.isdigit() for c in t),
    "punctuation": lambda t: not any(c.isalnum() for c in t),
    "starts with a capital": lambda t: t.strip()[:1].isupper(),
    "a small common word": lambda t: t.strip().lower() in SMALL,
    "a later part of a word": lambda t: t[:1].isalpha(),
    "a longer word in small letters": lambda t: t[:1] == " " and t.strip().islower() and t.strip().lower() not in SMALL,
}


def draw(known):
    """The random cells, the same number from every layer, and the controls. A known cell can be drawn like any other."""
    rng, size = random.Random(59), layers[0].mlp.down_proj.in_features
    cells = [(n, c) for n in range(STAGES) for c in sorted(rng.sample(range(size), PER_LAYER))]
    return cells, rng.sample(sorted(set(known) - set(cells)), CONTROLS)


def known():
    """{cell: side} of the 30 cells that passed twice."""
    out = {(c["layer"], c["cell"]): c["sign"] for c in json.loads(f.PAGE.read_text(encoding="utf-8")) if c.get("from") == 57}
    assert len(out) == 30
    return out


def side(x):
    """The side that reaches furthest from the middle, and how far the other side reaches compared with it."""
    up, down = (peak - mid for mid, peak in (m.scale(x), m.scale(-x)))
    return (1 if up >= down else -1), (min(up, down) / max(up, down) if max(up, down) > 0 else 0.0)


def wilson(hits, n, z=1.96):
    """95% margin of a share. Also sensible when nothing or everything hits."""
    p = hits / n
    mid, half = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


def share(right, lucky, n):
    """The share that can be named with luck taken off, and its margin (on the wide side)."""
    fix = lambda p, q: max(0.0, (p - q) / (1 - q)) if q < 1 else 0.0
    (low, high), (least, most) = wilson(right, n), wilson(lucky, n)
    return fix(right / n, lucky / n), fix(low, most), fix(high, least)


def decide(right, lucky, untested, n, controls):
    """Rule 2. Both strong answers have to survive the least friendly reading of the untested cells."""
    if share(right, lucky, n)[1] > 0.5:
        return "FAR"
    if share(right + untested, lucky, n)[2] < 0.25:
        return "WRONG PLACE" if controls >= CONTROLS_NEEDED else "NO ANSWER"
    return "BETWEEN"


def difference(hits, n, hits2, n2):
    """The first share minus the second, with its 95% margin."""
    p, q, (low, high), (low2, high2) = hits / n, hits2 / n2, wilson(hits, n), wilson(hits2, n2)
    return p - q, p - q - ((p - low) ** 2 + (high2 - q) ** 2) ** 0.5, p - q + ((high - p) ** 2 + (q - low2) ** 2) ** 0.5


def fits(rule, words):
    name, yes = rule
    return [int(PLAIN[name](w) == yes) for w in words]


def plain_rule(on, off):
    """The plain rule (or its opposite) that best tells these words apart."""
    good = lambda rule: sum(fits(rule, on)) / len(on) - sum(fits(rule, off)) / len(off)
    return max(((name, yes) for name in PLAIN for yes in (True, False)), key=good)


def swap(is_random, rng):
    """Wrong names, swapped among the random cells and among the controls; and the book with the right name."""
    wrong, book = {}, [0] * len(is_random)
    for kind in (True, False):
        mine = [k for k, r in enumerate(is_random) if r == kind]
        w, right = importlib.import_module("55_explain_a_prompt").swap_in_halves(len(mine), rng)
        wrong |= {mine[a]: mine[z] for a, z in w.items()}
        for i, k in enumerate(mine):
            book[k] = right[i]
    assert all(a != z for a, z in wrong.items())
    return wrong, book


def texts():
    """The rows of 57 (A, B), and extra sentences from the same halves of the articles."""
    first = torch.load(SAVES / "cells_54.pt")["rows"]
    old, everything = {tuple(r) for rows in first for r in rows}, importlib.import_module("08_ordinary_text").sentences()
    random.Random(590).shuffle(everything)
    extra, seen = [], set(old)  # shared: a few sentences stand in articles of both halves
    for half in (0, 1):
        some = []
        for a, t in everything:
            if a % 2 == half and "<unk>" not in t and len(some) < EXTRA:
                r = b.rows_of([t])[0][:48]
                if len(r) >= 12 and tuple(r) not in seen:
                    seen.add(tuple(r))
                    some.append(r)
        extra.append(sorted(some, key=len))
    return first, extra


def measured(name, rows, cells):
    """over_text in chunks that are saved, so that a stop (heat) costs little."""
    PARTS.mkdir(exist_ok=True)
    found, places = [], []
    for at in range(0, len(rows), CHUNK):
        file, some = PARTS / f"{name}_{at}.pt", rows[at : at + CHUNK]
        saved = torch.load(file) if file.exists() else None
        if saved is None or saved["cells"] != cells or saved["rows"] != some:
            values, where = b.over_text(some, cells)
            saved = {"cells": cells, "rows": some, "values": values, "places": where}
            torch.save(saved, file)
        found.append(saved["values"])
        places += [(at + r, j) for r, j in saved["places"]]
    return torch.cat(found), places


def sides_in_57():
    """How often our rule for the side picks the side that 57 took from an answer."""
    s = torch.load(f.PLACE)
    same = [side(s["sides"][0][0][:, k])[0] == sign for k, sign in enumerate(s["signs"].values())]
    return sum(same), len(same)


def both(first, extra, shift):
    """One cell over the first and the extra sentences together."""
    return torch.cat([first[0], extra[0]]), first[1] + [(r + shift, j) for r, j in extra[1]]


def pick_text(first, extra, shift, mid, peak, needed, rng):
    """(which text, values, places, all strong places): the text of 57 if it has enough strong sentences, else with the extra ones, else None."""
    for name, some in (("first", first), ("extra", both(first, extra, shift) if extra else None)):
        if some:
            on = m.strong(*some, mid, peak, rng, 10**9)
            if len(on) >= needed:
                return name, *some, on
    return None, None, None, None


def column(table, cells, cell):
    """The values of one cell from a measured table, or None if it was not measured there."""
    return (table[0][:, cells.index(cell)], table[1]) if cell in cells else None


def collect():
    first, extra = texts()
    (cells, controls), sign_of = draw(known()), known()
    everyone = cells + controls
    values, places = measured("first_A", first[0], everyone)
    signs, other, scales = {}, {}, {}
    for k, c in enumerate(everyone):
        signs[c], other[c] = side(values[:, k])
        if c in controls:
            signs[c] = sign_of[c]
        scales[c] = m.scale(values[:, k] * signs[c])
    turned = lambda table, some: (table[0] * torch.tensor([signs[c] for c in some]), table[1])
    text = {"A": turned((values, places), everyone), "B": turned(measured("first_B", first[1], everyone), everyone)}
    rng, few = random.Random(59), []
    for c in everyone:
        enough = [len(m.strong(*column(text[h], everyone, c), *scales[c], rng, n)) == n for h, n in (("A", f.NEEDED), ("B", f.PIECES))]
        if not all(enough):
            few.append(c)
    more = {h: turned(measured(f"extra_{h}", extra[i], few), few) for i, h in enumerate("AB")} if few else {"A": None, "B": None}

    lines, came, plain, often, strong_in = {}, {}, {}, {}, {}
    for c in everyone:
        mid, peak = scales[c]
        table = column(text["A"], everyone, c)
        strong_in[c] = len(m.strong(*table, mid, peak, rng, 10**9))
        often[c] = (table[0] >= mid + (peak - mid) / 2).double().mean().item() if peak > mid else 0.0
        came[c], x, where, wide = pick_text(table, column(more["A"], few, c) if few else None, len(first[0]), mid, peak, f.NEEDED, rng)
        if came[c] is None:
            continue
        rows, half = first[0] + extra[0], x.argsort()[: len(x) // 2]
        words = lambda some: [b.spell(rows[where[i][0]][where[i][1]]) for i in some]
        plain[c] = plain_rule(words(wide[:200]), words(half[rng.sample(range(len(half)), min(200, len(half)))].tolist()))
        # The sheet is made as in 57: the 5 strongest, 11 that are strong, 3 where it is off.
        wide = wide[:11]
        top, seen = [], {where[i][0] for i in wide}
        for i in x.topk(min(200, len(x))).indices.tolist():
            if where[i][0] not in seen and len(top) < 5:
                seen.add(where[i][0])
                top.append(i)
        away = [half[i].item() for i in rng.sample(range(len(half)), 3)]
        lines[c] = "\n".join(f" {(x[i] - mid) / (peak - mid):4.0%} {b.piece(rows[where[i][0]], where[i][1], 12)}" for i in top + wide + away)
    order = rng.sample(list(lines), len(lines))
    torch.save({"cells": cells, "controls": controls, "signs": signs, "scales": scales, "other": other, "from": came, "plain": plain, "often": often,
                "strong_in": strong_in, "number": {c: str(i) for i, c in enumerate(order)}, "few": few, "rows": first[1] + extra[1], "shift": len(first[1]), "B": text["B"], "extra B": more["B"]}, PLACE)
    for part in range(NAMERS):
        folder = SHEETS / str(part)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sheet.txt").write_text("\n\n".join(f"=== cell {i}\n{lines[order[i]]}" for i in range(part, len(order), NAMERS)), encoding="utf-8")
        (folder / "task.txt").write_text(NAMER, encoding="utf-8")
    count = lambda how: sum(came[c] == how for c in cells)
    print(f"{len(cells)} random cells: {count('first')} often on, {count('extra')} only with the extra sentences, {count(None)} too rare to name")
    print(f"Named below their middle: {sum(signs[c] < 0 for c in cells)}. The other side reaches at least 2/3 as far: {sum(other[c] >= 2 / 3 for c in cells)}")
    print(f"Controls on the sheets: {sum(c in lines for c in controls)} of {len(controls)}")
    print("Our rule for the side picks the side of 57 in {} of its {} cells".format(*sides_in_57()))


def quiz():
    s, names = torch.load(PLACE), {}
    for part in range(NAMERS):
        names |= json.loads((SHEETS / str(part) / "names.json").read_text(encoding="utf-8"))
    assert set(names) == set(s["number"].values()), "every cell on the sheets needs a name"
    long = [i for i, x in names.items() if not 0 < len(x.split()) <= f.LONGEST]
    assert not long, f"descriptions of more than {f.LONGEST} words: {long}"
    everyone, rng, usable = s["cells"] + s["controls"], random.Random(591), []
    for c in s["number"]:
        some = column(s["B"], everyone, c)
        came, x, where, on = pick_text(some, column(s["extra B"], s["few"], c) if s["few"] else None, s["shift"], *s["scales"][c], f.PIECES, rng)
        if came:
            low = x.argsort().tolist()[: len(x) // 2]
            usable.append((c, came, [where[i] for i in on[: f.PIECES]], [where[i] for i in rng.sample(low, f.PIECES)]))
    controls = set(s["controls"])
    wrong, right_book = swap([c not in controls for c, *_ in usable], rng)
    key, books = {"where": []}, ([], [])
    for item, k in enumerate(rng.sample(range(len(usable)), len(usable))):
        c, came, on, off = usable[k]
        pieces = [(p, 1) for p in on] + [(p, 0) for p in off]
        rng.shuffle(pieces)
        plain = fits(s["plain"][c], [b.spell(s["rows"][r][j]) for (r, j), _ in pieces])
        key["where"].append({"cell": list(c), "text": came, "truth": [t for _, t in pieces], "right with": right_book[k], "name": names[s["number"][c]],
                             "plain": sum(p == t for p, (_, t) in zip(plain, pieces))})
        lines = "\n".join(f"{i + 1}. {b.piece(s['rows'][r], j)}" for i, ((r, j), _) in enumerate(pieces))
        for book in (0, 1):
            whose = usable[k if right_book[k] == book else wrong[k]][0]
            books[book].append(f"## Item {item}\nDescription: {names[s['number'][whose]]}\n{lines}")
    for book in (0, 1):  # two halves per book, so four judges
        for half in (0, 1):
            folder = BOOKS / f"{book}{half}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "book.txt").write_text("\n\n".join(books[book][half::2]), encoding="utf-8")
            (folder / "task.txt").write_text(JUDGE, encoding="utf-8")
    KEY.write_text(json.dumps(key), encoding="utf-8")
    print(f"{sum(c not in controls for c, *_ in usable)} of {len(s['cells'])} random cells can be tested, and {sum(c in controls for c, *_ in usable)} of {len(controls)} controls")


def marked():
    key, said = json.loads(KEY.read_text(encoding="utf-8"))["where"], []
    for book in (0, 1):
        a = {}
        for half in (0, 1):
            a |= json.loads((BOOKS / f"{book}{half}" / "answers.json").read_text(encoding="utf-8"))
        assert set(a) == {str(i) for i in range(len(key))}
        assert all(set(x) <= set(range(1, 2 * f.PIECES + 1)) for x in a.values())
        said.append([[int(i + 1 in a[str(item)]) for i in range(2 * f.PIECES)] for item in range(len(a))])
    return {tuple(v["cell"]): {**v, "right": r, "wrong": w, "holds": r >= LINE and r > w} for v, (r, w) in zip(key, m.marks(key, said))}


def score():
    s, table = torch.load(PLACE), marked()
    cells, n = s["cells"], len(s["cells"])
    for c in sorted(cells + s["controls"], key=lambda c: (c in s["controls"], -table[c]["right"] if c in table else 1)):
        v, kind = table.get(c), "control" if c in s["controls"] else f"in {s['strong_in'][c]} sentences of A"
        if v:
            print(f"{'holds' if v['holds'] else '  -  '} {c[0]}/{c[1]:<5} {v['right']:2}/16 (wrong name {v['wrong']:2}, plain rule {v['plain']:2}) {v['name']} [{kind}]")
        else:
            print(f"rare  {c[0]}/{c[1]:<5} could not be tested [{kind}]")
    tested = [table[c] for c in cells if c in table]
    holds, lucky, rare = sum(v["holds"] for v in tested), sum(v["wrong"] >= LINE for v in tested), n - len(tested)
    sure = sum(table[c]["holds"] for c in s["controls"] if c in table)
    print(f"\nControls: {sure} of {CONTROLS} hold -> rule 1 {'true' if sure >= CONTROLS_NEEDED else 'NOT true'}")
    print(f"Random cells: {holds} of {n} hold, {len(tested) - holds} do not, {rare} too rare to test. Wrong names that reach {LINE} of 16: {lucky}")
    show = "{:.1%} (margin {:.1%} to {:.1%})".format
    print(f"Share with a name, luck taken off: {show(*share(holds, lucky, n))}; if all that were too rare held as well: {show(*share(holds + rare, lucky, n))}")
    print(f"-> {decide(holds, lucky, rare, n, sure)}")
    let_in = [c for c in cells if s["from"][c] == "first"]
    same = sum(c in table and table[c]["text"] == "first" and table[c]["holds"] for c in let_in)
    if let_in:
        d, low, high = difference(same, len(let_in), *IN_57)
        print(f"Side by side with 57: {same} of {len(let_in)} = {same / len(let_in):.1%} against {IN_57[0]} of {IN_57[1]} = {IN_57[0] / IN_57[1]:.1%}, difference {d:+.1%} (margin {low:+.1%} to {high:+.1%})")
        print(f"-> rule 3: {'we cannot tell' if low <= 0 <= high else 'the picked cells were easier' if high < 0 else 'the picked cells were harder'}")
    if tested:
        x = torch.tensor([(v["right"], v["wrong"]) for v in tested], dtype=torch.double) / (2 * f.PIECES)
        print(f"As a group (no rule): right names {x[:, 0].mean():.1%}, wrong names {x[:, 1].mean():.1%} (57: 72.5% and 51.2%)")
    print(f"Of the {holds} that hold, a plain rule does as well (>= {LINE}) for {sum(v['holds'] and v['plain'] >= LINE for v in tested)}; it reaches the line for {sum(v['plain'] >= LINE for v in tested)} of the {len(tested)} tested")
    for low in range(0, STAGES, STAGES // 3):
        some = [c for c in cells if low <= c[0] < low + STAGES // 3]
        print(f"Layers {low} to {low + STAGES // 3 - 1}: {sum(c in table and table[c]['holds'] for c in some)} of {len(some)} hold, {sum(c not in table for c in some)} too rare")


if __name__ == "__main__":
    {"collect": collect, "quiz": quiz, "score": score}[sys.argv[1]]()
