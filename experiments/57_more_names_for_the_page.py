"""More small cells for the page: name them, test the names blind, also in everyday sentences.

After 54 (names for WHERE a cell is on held for half of the cells) and 56 (they went on the page).
Only WHERE, because names for what a cell does missed the bar twice.

  collect  the cells that help the next word most in 60 everyday beginnings (CHOOSE), none
           of 53 to 55, and only cells that are strongly on in >= 16 sentences of articles A.
           Writes sheets with places from articles A. Claude helpers, who see nothing
           else, write one description of at most 10 words per cell: data/names_57/*.json.
           These exact words are tested, and these exact words go on the page.
  quiz     WHERE, as in 54: 8 places from articles B where the cell is on (at least half its
           peak) and 8 from its lowest half. Every name once at its own cell, once at another.
  score    marks them.
  page     the 40 beginnings in UNSEEN, never used for choosing or naming. Wherever a cell of
           the page lights up (by the page's own rule), a blind judge gets two descriptions:
           its own, and one of a cell of the page that is NOT on there. Which one fits?
           At most 3 places per cell, so that a few busy cells do not decide.
  verdict  marks that.

Rules, fixed before the first run (Qwen only):
  1. The names hold: right names >= 75%, >= 15 points above wrong names, 95% margin above 0.
  2. Most cells can be named: >= half of the cells get >= 13 of 16 with their own name, and
     more than with the wrong one. We also count how many WRONG names reach 13 of 16.
  3. They fit on the page: the judge picks the right one in >= 75% of the places, and the
     95% margin (drawing whole cells) stays above 50%.
1 true: the cells that pass by themselves go on the page. 1 not true: none do.
3 not true: the page has to say that the descriptions often do not fit everyday sentences.
Also reported, no rule: in how many UNSEEN beginnings anything lights up, before and after.

Run from the project folder:
    .venv/Scripts/python.exe experiments/57_more_names_for_the_page.py collect|quiz|score|page|verdict
"""

import importlib
import json
import random
import sys
from pathlib import Path

import torch

from cool import rest
from which_model import ROOT, SAVES

m = importlib.import_module("54_names_for_what_cells_do")
b = m.b

CHOOSE = """I am going to the shop to buy some
My brother is older than
Please close the window, it is
The children are playing in the
We had dinner at a small Italian
He forgot his keys at
The phone is ringing, can you answer
She was angry because he had lied to
My favourite colour is
The film was so boring that we left before the
I drink my coffee with milk and
On Sunday we usually go to
The police arrested the man for
Our teacher gave us a lot of
The soup is too hot, wait until it cools
He is allergic to
The bus was late, so I missed the
She sings in a
The house has three bedrooms and a
I cannot find my glasses, have you seen
They got married in
The computer is slow, you should restart
My grandmother told me a story about
The dog is barking at the
You should wash your hands before you
We are planning a trip to
The match ended in a
He broke his leg while
The museum is closed on
I would rather stay at home than
The price of bread has gone
She wants to become a
The garden is full of
If it rains tomorrow, we will
The baby is crying because she is
He plays the guitar in a rock
There is a hole in my
The meeting has been moved to
Turn left at the traffic
The snow began to melt in
I have a headache, I need an
The bank is next to the
She wrote a letter to her
The farmer has ten cows and twenty
Everybody laughed when he fell off the
The shoes are too small for
A week has seven
The old bridge was destroyed during the
My car needs new
The scientist discovered a new kind of
He apologised for being
The plane landed safely in
The knife is very sharp, be
I read an interesting article about
The candidate lost the
We ran out of money, so we had to
The shop sells fruit and
They painted the walls
Her birthday is in
The opposite of day is""".splitlines()

UNSEEN = """The boy kicked the ball over the
My sister works as a nurse in a
In the evening we sat around the fire and told
The recipe needs two eggs and a cup of
He lost his job and could not pay the
The mouse ran away from the
Could you please pass me the
Last summer we went swimming in the
The king wore a golden
She turned off the light and went to
My parents live in a small village near
The train to Berlin leaves at
A spider has eight
The lawyer said that her client was
He opened the fridge and took out a bottle of
The students are studying for their
It is dangerous to swim here because of the
The queen has two sons and a
I bought a new pair of
The tree in front of our house is very
We watched the sun go down behind the
The thief climbed through the
She speaks English, Spanish and
The doctor said I should stop
The first man on the moon was
Every winter the birds fly
He put on his coat and walked out of the
The cake was made of chocolate and
The company fired hundreds of
At the zoo we saw lions and
You can pay with cash or by
The war lasted for more than ten
Her new book is about a girl who
My uncle is a fisherman, he owns a
The wind was so strong that the roof
The orchestra played a piece by
When I was young, I wanted to be an
The river flows into the
The soldiers marched through the
There are sixty minutes in an""".splitlines()

FIRST, PER, NEEDED, PIECES, LONGEST = 40, 2, 16, 8, 10
PLACE, SHEETS, NAMES = SAVES / "cells_57.pt", SAVES / "sheets_57", SAVES / "names_57"
PAGE = ROOT / "interface" / "dictionary.json"


def all_names():
    out = {}
    for f in sorted(NAMES.glob("*.json")):
        out |= json.loads(f.read_text(encoding="utf-8"))
    return out


def strengths(rows, cells):
    """{(layer, cell): how strongly it is on at every word, as the page shows it} for one sentence."""
    values, places = b.over_text([rows], [(c["layer"], c["cell"]) for c in cells])
    assert [j for _, j in places] == list(range(2, len(rows)))
    return [((values[:, k] * c["sign"] - c["mid"]) / (c["peak"] - c["mid"])).tolist() for k, c in enumerate(cells)]


def margin(groups, times=2000):
    """95% margin of the share of right answers, drawing whole cells, because places of one cell are alike."""
    rng, out = random.Random(0), []
    for _ in range(times):
        some = [x for g in rng.choices(groups, k=len(groups)) for x in g]
        out.append(sum(some) / len(some))
    out.sort()
    return out[int(times * 0.025)], out[int(times * 0.975)]


def questions(found, names, rng, most=3):
    """found = [(sentence, word, on: set, off: set)]. At most `most` places per cell; its name next to that of a cell that is off there."""
    per = {}
    for s, j, on, off in found:
        for c in on:
            per.setdefault(c, []).append((s, j, sorted(off)))
    out = []
    for c in sorted(per):
        for s, j, off in rng.sample(per[c], min(most, len(per[c]))):
            other = rng.choice([o for o in off if names[o] != names[c]])
            out.append({"sentence": s, "word": j, "cell": c, "other": other, "truth": rng.choice("AB")})
    rng.shuffle(out)
    return out


def collect():
    old = {tuple(c[:2]) for q in torch.load(SAVES / "cells.pt")["questions"] for c in q["cells"]}
    s = torch.load(SAVES / "cells_54.pt")
    old |= set(s["signs"]) | set(torch.load(SAVES / "cells_55.pt")["signs"])
    rows, usual, signs = s["rows"], s["usual"], {}
    for text in CHOOSE:
        ids = b.rows_of([text])[0]
        got, chance, slopes = b.cells_at_last(ids, slopes=True)
        guess = [divmod(i, got.shape[1]) for i in ((got.cpu() - usual) * slopes.cpu()).flatten().topk(200).indices.tolist()]
        guess = [c for c in guess if c not in old and c not in signs][:FIRST]
        real = chance.max() - b.with_cells(ids, [{c: usual[c]} for c in guess])[:, chance.argmax()]
        for i in real.topk(PER).indices.tolist():
            signs[guess[i]] = 1 if got[guess[i]] > usual[guess[i]] else -1
        rest()
    tried = list(signs)
    values, places = b.over_text(rows[0], tried)
    keep, lines, rng = [], [], random.Random(57)
    for k, (n, c) in enumerate(tried):
        x = values[:, k] * signs[n, c]
        mid, peak = m.scale(x)
        wide = m.strong(x, places, mid, peak, rng, 10**9)
        if len(wide) < NEEDED:
            continue
        keep.append((n, c))
        wide = wide[:11]
        top, seen = [], {places[i][0] for i in wide}
        for i in x.topk(200).indices.tolist():
            if places[i][0] not in seen and len(top) < 5:
                seen.add(places[i][0])
                top.append(i)
        half = x.argsort()[: len(x) // 2]
        away = [half[i].item() for i in rng.sample(range(len(half)), 3)]
        lines.append(f"=== {n}/{c}\n" + "\n".join(f" {(x[i] - mid) / (peak - mid):4.0%} {b.piece(rows[0][places[i][0]], places[i][1], 12)}" for i in top + wide + away))
    signs = {c: signs[c] for c in keep}
    index = [tried.index(c) for c in keep]
    torch.save({"signs": signs, "usual": usual, "rows": rows, "sides": [(values[:, index], places), b.over_text(rows[1], keep)]}, PLACE)
    order = rng.sample(range(len(lines)), len(lines))
    for part in range(3):
        folder = SHEETS / str(part)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sheet.txt").write_text("\n\n".join(lines[i] for i in order[part::3]), encoding="utf-8")
    print(f"{len(tried)} cells chosen, {len(keep)} are strongly on in >= {NEEDED} sentences of A")


def quiz():
    s, names = torch.load(PLACE), all_names()
    signs, rows = s["signs"], s["rows"][1]
    assert {f"{n}/{c}" for n, c in signs} == set(names) and all(len(x.split()) <= LONGEST for x in names.values())
    rng, usable = random.Random(571), []
    for k, (cell, sign) in enumerate(signs.items()):
        mid, peak = m.scale(s["sides"][0][0][:, k] * sign)
        x, places = s["sides"][1][0][:, k] * sign, s["sides"][1][1]
        on = m.strong(x, places, mid, peak, rng, PIECES)
        if len(on) == PIECES:
            low = x.argsort().tolist()[: len(x) // 2]
            usable.append((cell, [places[i] for i in on], [places[i] for i in rng.sample(low, PIECES)]))
        else:
            print(f"{cell}: only {len(on)} strong pieces in B, counts as failed")
    key = {"cells": [f"{n}/{c}" for (n, c), _, _ in usable], "all": len(signs), "where": []}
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
    for book in (0, 1):  # two halves per book, so four judges
        for half in (0, 1):
            folder = SAVES / "quiz_57" / f"{book}{half}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "book.txt").write_text("\n\n".join(books[book][half::2]), encoding="utf-8")
    (SAVES / "quiz57_key.json").write_text(json.dumps(key), encoding="utf-8")
    print(f"{len(usable)} of {len(signs)} cells can be tested")


def marked():
    """The key and, per item, how many pieces were judged right with the right and with the wrong name."""
    key, said = json.loads((SAVES / "quiz57_key.json").read_text()), []
    for book in (0, 1):
        a = {}
        for half in (0, 1):
            a |= json.loads((SAVES / "quiz_57" / f"{book}{half}" / "answers.json").read_text())
        assert set(a) == {str(i) for i in range(len(key["where"]))}
        said.append([[int(i + 1 in a[str(item)]) for i in range(2 * PIECES)] for item in range(len(a))])
    return key, m.marks(key["where"], said)


def passed():
    key, score = marked()
    return [key["cells"][v["cell"]] for v, (right, wrong) in zip(key["where"], score) if right >= 13 and right > wrong]


def score():
    (key, marks), names = marked(), all_names()
    x = torch.tensor(marks, dtype=torch.double) / (2 * PIECES)
    gap = (x[:, 0] - x[:, 1])[torch.randint(len(x), (2000, len(x)), generator=torch.Generator().manual_seed(0))].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    right, wrong = x.mean(0).tolist()
    hold = passed()
    for v, (r, w) in sorted(zip(key["where"], marks), key=lambda t: -t[1][0]):
        label = key["cells"][v["cell"]]
        print(f"{'holds' if label in hold else '  -  '} {label:8} {r:2}/16 (wrong name {w:2}) {names[label]}")
    lucky = sum(w >= 13 for _, w in marks)
    print(f"\nRight names {right:.1%}, wrong names {wrong:.1%} (margin of the difference {gap[0]:+.1%} to {gap[1]:+.1%})")
    print(f"{len(hold)} of {key['all']} cells hold ({len(marks)} testable). Wrong names that reach 13 of 16: {lucky}")
    print(f"-> rule 1 {'true' if right >= .75 and right - wrong >= .15 and gap[0] > 0 else 'NOT true'}, rule 2 {'true' if len(hold) >= key['all'] / 2 else 'NOT true'}")


def new_cells():
    """The cells that hold, as the page wants them."""
    s, names, hold, out = torch.load(PLACE), all_names(), set(passed()), []
    for k, ((n, c), sign) in enumerate(s["signs"].items()):
        if f"{n}/{c}" in hold:
            mid, peak = m.scale(s["sides"][0][0][:, k] * sign)
            out.append({"layer": n, "cell": c, "sign": sign, "mid": mid, "peak": peak, "when": names[f"{n}/{c}"], "pushes": "", "test": "blind"})
    return out


def page():
    before = [c for c in json.loads(PAGE.read_text(encoding="utf-8")) if c.get("from") != 57]
    cells = before + new_cells()
    names, found, lit = [c["when"] for c in cells], [], []
    for s, text in enumerate(UNSEEN):
        on = strengths(b.rows_of([text])[0], cells)
        for j in range(len(on[0])):
            here = {c for c, x in enumerate(on) if x[j] >= 0.5}
            found.append((s, j + 2, here, {c for c, x in enumerate(on) if x[j] < 0.2}))
        lit.append((sum(max(x) >= 0.5 for x in on[: len(before)]), sum(max(x) >= 0.5 for x in on)))
    count = lambda side: (sum(x[side] > 0 for x in lit), sum(x[side] for x in lit) / len(lit))
    print("UNSEEN sentences where something lights up: before {} of 40 ({:.1f} cells each), after {} of 40 ({:.1f} each)".format(*count(0), *count(1)))
    asked = questions(found, names, random.Random(572))
    folder = SAVES / "page_57"
    folder.mkdir(exist_ok=True)
    lines = []
    for i, q in enumerate(asked):
        own, other = names[q["cell"]], names[q["other"]]
        first, second = (own, other) if q["truth"] == "A" else (other, own)
        lines.append(f"{i}. {b.piece(b.rows_of([UNSEEN[q['sentence']]])[0], q['word'], 99)}\n   A: {first}\n   B: {second}")
        q["new"] = q["cell"] >= len(before)
    (folder / "book.txt").write_text("\n".join(lines), encoding="utf-8")
    (SAVES / "page57_key.json").write_text(json.dumps({"asked": asked, "names": names}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(asked)} questions about {len({q['cell'] for q in asked})} of {len(cells)} cells")


def verdict():
    key, said = json.loads((SAVES / "page57_key.json").read_text(encoding="utf-8")), json.loads((SAVES / "page_57" / "answers.json").read_text())
    assert set(said) == {str(i) for i in range(len(key["asked"]))}
    for title, pick in (("all", lambda q: True), ("new cells", lambda q: q["new"]), ("cells that were on the page", lambda q: not q["new"])):
        per = {}
        for i, q in enumerate(key["asked"]):
            if pick(q):
                per.setdefault(q["cell"], []).append(said[str(i)] == q["truth"])
        every = [x for g in per.values() for x in g]
        low, high = margin(list(per.values()))
        print(f"{title}: right one picked in {sum(every)} of {len(every)} places = {sum(every) / len(every):.1%} (margin {low:.0%} to {high:.0%})")
        if title == "all":
            ok = sum(every) / len(every) >= 0.75 and low > 0.5
            print(f"-> rule 3 {'true' if ok else 'NOT true'}")
    for i, q in enumerate(key["asked"]):
        if said[str(i)] != q["truth"]:
            words = b.piece(b.rows_of([UNSEEN[q["sentence"]]])[0], q["word"], 99)
            print(f"   missed: {words} | {key['names'][q['cell']]} | picked: {key['names'][q['other']]}")


if __name__ == "__main__":
    {"collect": collect, "quiz": quiz, "score": score, "page": page, "verdict": verdict}[sys.argv[1]]()
