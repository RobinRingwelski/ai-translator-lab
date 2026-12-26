"""Second try at naming the small cells (after 53): where a cell is on AND what it does.

What was wrong in 53: names said only where a cell is on, and many "on" pieces were
barely on. Here: new questions, new cells (none of 53), two names per cell.

  collect  the 5 most helpful new cells for 10 questions, their values over ordinary
           text (articles A for naming, articles B for the test), and the sheets.
           Claude writes data/cell_names_54.json: {"layer/cell": {"where", "does"}}.
  quiz     per cell 8 pieces from articles B where it is at least half as strong as its
           peak (peak = its ten strongest in A; one piece per sentence).
           WHERE books: those 8 and 8 from its lowest half; which are on?
           DOES books: at the same 8 places, what the next word loses and gains when
           this cell is set to its average, next to the same for another cell of the
           layer that adds about as much there; which list belongs to the description?
           Four blind judges. Every name is judged once at its own cell, once at another.
  judge    compares.

Rules, fixed before the first run (Qwen only):
  1. WHERE: right names >= 75%, >= 15 points above wrong names, 95% margin above 0.
  2. DOES: the same bar (guessing = 50%).
  3. >= half of ALL chosen cells hold by themselves: where >= 13 of 16, does >= 7 of 8,
     both better than with the wrong name. A cell without 8 strong pieces in B fails.
1 and 2 true: single cells can go into a dictionary (3: most of them, or only some).
Only one true: we can only read that side. Both not true: go for combinations.

Run from the project folder:
    .venv/Scripts/python.exe experiments/54_names_for_what_cells_do.py collect|quiz|judge
"""

import importlib
import json
import random
import sys

import torch

from cool import rest
from lab import layers, model
from which_model import SAVES

b = importlib.import_module("53_a_dictionary_of_cells")

QUESTIONS = [
    ("The largest planet in the solar system is", "Of all the planets, the biggest one is"),
    ("The colour of the sky is", "On a clear day the sky is"),
    ("He put the letter in an", "She folded the paper and put it in an"),
    ("Water is made of hydrogen and", "A water molecule contains hydrogen and"),
    ("Bees make", "In the hive, the bees produce"),
    ("The king and the", "Long live the king and the"),
    ("Ladies and", "Good evening, ladies and"),
    ("January, February,", "The first months are January, February and"),
    ("He plays football for a living, he is a professional", "She earns money with tennis, she is a professional"),
    ("The baby started to", "Suddenly the baby began to"),
    ("Merry Christmas and a happy new", "We wish you a happy new"),
    ("The United States of", "He was president of the United States of"),
    ("The opposite of up is", "The lift does not go up, it goes"),
    ("In Japan people speak", "Everyone in Japan can speak"),
    ("Fish live in the", "Whales and sharks live in the"),
    ("As far as I", "He is not here, as far as I"),
    ("The train arrived at the", "They waited for the train at the"),
    ("You need a key to open the", "He took the key and opened the"),
    ("She was born in the year", "The old man was born in the year"),
    ("The bird flew over the", "A large bird was flying over the"),
    ("Ten minus five is", "If you take five from ten, you get"),
    ("The teacher asked the students to write an", "For homework, the pupils had to write an"),
    ("It was raining, so she took her", "Because of the rain he opened his"),
    ("Last but not", "And finally, last but not"),
]
MANY, PER, ON, LIST = 10, 5, 8, 5
PLACE, NAMES = SAVES / "cells_54.pt", SAVES / "cell_names_54.json"


def scale(x):
    """The middle and the peak of a cell over text."""
    return x.median().item(), x.topk(10).values.mean().item()


def strong(x, places, mid, peak, rng, many):
    """Places at least half as strong as the peak, one per sentence, drawn at random."""
    found = [i for i in range(len(x)) if x[i] >= mid + (peak - mid) / 2] if peak > mid else []
    rng.shuffle(found)
    seen, out = set(), []
    for i in found:
        if places[i][0] not in seen:
            seen.add(places[i][0])
            out.append(i)
    return out[:many]


def effect(ids, cells, usual):
    """Per cell: the words whose chance falls and rises most when it is set to its average at the last word."""
    before = b.with_cells(ids, [{}] + [{c: usual[c]} for c in cells]).exp()
    out = []
    for after in before[1:]:
        change = after - before[0]
        out.append(((-change).topk(LIST).indices.tolist(), change.topk(LIST).indices.tolist(), change.abs().sum().item() / 2))
    return out


def told(e):
    say = lambda some: ", ".join(repr(b.spell(i)) for i in some)
    return f"less likely: {say(e[0])}; more likely: {say(e[1])}"


def similar(got, usual, n, c, taken):
    """Another cell of the layer that adds about as much at this place."""
    size = layers[n].mlp.down_proj.weight.detach().norm(dim=0).cpu()
    away = (got[n].cpu() - usual[n]).abs() * size
    return next(i for i in (away - away[c]).abs().argsort().tolist() if i != c and (n, i) not in taken)


def swap_names(many, rng):
    """Everyone gets another one's name, every name once; and which book has the right name."""
    order = rng.sample(range(many), many)
    half = set(rng.sample(range(many), many // 2))
    return dict(zip(order, order[1:] + order[:1])), [0 if k in half else 1 for k in range(many)]


def marks(key, said):
    """[cell, right name / wrong name]: how many are judged right. key = [{"truth": [...], "right with": book}]."""
    out = []
    for k, v in enumerate(key):
        assert all(len(said[book][k]) == len(v["truth"]) for book in (0, 1))
        got = [sum(a == t for a, t in zip(said[book][k], v["truth"])) for book in (0, 1)]
        out.append((got[v["right with"]], got[1 - v["right with"]]))
    return out


def collect():
    old = {tuple(c[:2]) for q in torch.load(SAVES / "cells.pt")["questions"] for c in q["cells"]}
    rows = b.texts(2400)
    usual = b.over_text(rows[0][::4]).cpu()
    signs, used = {}, 0
    for first, second in QUESTIONS:
        ids, again = b.rows_of((first, second))
        got, chance, slopes = b.cells_at_last(ids, slopes=True)
        answer, word = chance.argmax().item(), b.spell(chance.argmax().item())
        other = b.cells_at_last(again)[1].argmax().item()
        good = other == answer and word.strip().isalpha() and used < MANY
        print(f"{'use ' if good else 'skip'} {first!r} -> {word!r} {chance.max().exp():.0%} | wording 2: {b.spell(other)!r}")
        if not good:
            continue
        guess = [divmod(i, got.shape[1]) for i in ((got.cpu() - usual) * slopes.cpu()).flatten().topk(120).indices.tolist()]
        guess = [c for c in guess if c not in old and c not in signs][:60]
        real = chance[answer] - b.with_cells(ids, [{c: usual[c]} for c in guess])[:, answer]
        for i in real.topk(PER).indices.tolist():
            signs[guess[i]] = 1 if got[guess[i]] > usual[guess[i]] else -1
        used += 1
        rest()
    cells = list(signs)
    sides = [b.over_text(r, cells) for r in rows]
    torch.save({"signs": signs, "usual": usual, "rows": rows, "sides": sides}, PLACE)
    table = model.lm_head.weight.detach()
    centred, rng = table - table.mean(0), random.Random(54)
    (values, places), lines = sides[0], []
    for k, ((n, c), sign) in enumerate(signs.items()):
        x = values[:, k] * sign
        mid, peak = scale(x)
        wide = strong(x, places, mid, peak, rng, 9)
        top, seen = [], {places[i][0] for i in wide}
        for i in x.topk(60).indices.tolist():
            if places[i][0] not in seen and len(top) < 5:
                seen.add(places[i][0])
                top.append(i)
        push = sign * (layers[n].mlp.down_proj.weight[:, c].detach() * model.model.norm.weight.detach()) @ centred.T
        words = lambda p: ", ".join(b.spell(i).strip() for i in p.topk(9).indices.tolist())
        lines.append(f"\n=== {n}/{c} {sign:+d} UP: {words(push)} DOWN: {words(-push)}")
        for i in top + wide:
            r, j = places[i]
            lines.append(f" {(x[i] - mid) / (peak - mid):4.0%} {b.piece(rows[0][r], j, 11)}")
        for i in (wide + top)[:3]:
            r, j = places[i]
            e = effect(rows[0][r][: j + 1], [(n, c)], usual)[0]
            lines.append(f"   off at [[{b.spell(rows[0][r][j])}]] ({e[2]:.0%} moves): {told(e)}")
        rest()
    (SAVES / "cell_sheets_54.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(cells)} cells, {len(sides[0][1])} and {len(sides[1][1])} places")


def quiz():
    s, names = torch.load(PLACE), json.loads(NAMES.read_text(encoding="utf-8"))
    signs, usual, rows = s["signs"], s["usual"], s["rows"][1]
    assert {f"{n}/{c}" for n, c in signs} == set(names)
    rng, usable = random.Random(541), []
    for k, (cell, sign) in enumerate(signs.items()):
        mid, peak = scale(s["sides"][0][0][:, k] * sign)
        x, places = s["sides"][1][0][:, k] * sign, s["sides"][1][1]
        on = strong(x, places, mid, peak, rng, ON)
        if len(on) == ON:
            low = x.argsort().tolist()[: len(x) // 2]
            usable.append((cell, [places[i] for i in on], [places[i] for i in rng.sample(low, ON)]))
        else:
            print(f"{cell}: only {len(on)} strong pieces, cannot be tested")
    key = {"cells": [f"{n}/{c}" for (n, c), _, _ in usable], "all": len(signs)}
    text = lambda p: b.piece(rows[p[0]], p[1])
    for part in ("where", "does"):
        wrong, right_book = swap_names(len(usable), rng)
        books, key[part], order = ([], []), [], rng.sample(range(len(usable)), len(usable))
        for item, k in enumerate(order):
            cell, on, off = usable[k]
            if part == "where":
                both = [(p, 1) for p in on] + [(p, 0) for p in off]
                rng.shuffle(both)
                truth, lines = [t for _, t in both], [f"{i + 1}. {text(p)}" for i, (p, _) in enumerate(both)]
            else:
                truth, lines = [], []
                for i, (r, j) in enumerate(on):
                    ids = rows[r][: j + 1]
                    got = b.cells_at_last(ids)[0]
                    pair = effect(ids, [cell, (cell[0], similar(got, usual, *cell, signs))], usual)
                    first = rng.random() < 0.5
                    truth.append("A" if first else "B")
                    one, two = pair if first else pair[::-1]
                    lines.append(f"{i + 1}. {text((r, j))}\n   A: {told(one)}\n   B: {told(two)}")
                rest()
            key[part].append({"cell": k, "truth": truth, "right with": right_book[k]})
            for book in (0, 1):
                name = names[key["cells"][k if right_book[k] == book else wrong[k]]][part]
                books[book].append(f"\n## Item {item}\nDescription: {name}\n" + "\n".join(lines))
        for book in (0, 1):
            (SAVES / f"quiz54_{part}_{book}.txt").write_text("\n".join(books[book]), encoding="utf-8")
    (SAVES / "quiz54_key.json").write_text(json.dumps(key), encoding="utf-8")
    print(f"{len(usable)} of {len(signs)} cells can be tested")


def judge():
    key, names = json.loads((SAVES / "quiz54_key.json").read_text()), json.loads(NAMES.read_text(encoding="utf-8"))
    table, ok = {}, []
    for part, size in (("where", 2 * ON), ("does", ON)):
        said = []
        for book in (0, 1):
            a = json.loads((SAVES / f"quiz54_answers_{part}_{book}.json").read_text())
            a = [a[str(i)] for i in range(len(key[part]))]
            said.append([[int(i + 1 in x) for i in range(size)] for x in a] if part == "where" else a)
        score = marks(key[part], said)
        for v, m in zip(key[part], score):
            table.setdefault(v["cell"], {})[part] = m
        x = torch.tensor(score, dtype=torch.double) / size
        gap = (x[:, 0] - x[:, 1])[torch.randint(len(x), (2000, len(x)), generator=torch.Generator().manual_seed(0))].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
        right, wrong = x.mean(0).tolist()
        ok.append(right >= 0.75 and right - wrong >= 0.15 and gap[0] > 0)
        print(f"{part.upper()}: right names {right:.1%}, wrong names {wrong:.1%} (margin of the difference {gap[0]:+.1%} to {gap[1]:+.1%})")
    where = lambda t: t["where"][0] >= 13 and t["where"][0] > t["where"][1]
    does = lambda t: t["does"][0] >= 7 and t["does"][0] > t["does"][1]
    for k in sorted(table):
        t, name = table[k], names[key["cells"][k]]
        print(f"{'BOTH ' if where(t) and does(t) else 'where' if where(t) else 'does ' if does(t) else '  -  '} {key['cells'][k]:8} where {t['where'][0]:2}/16 (wrong {t['where'][1]:2}) does {t['does'][0]}/8 (wrong {t['does'][1]}) | {name['where'][:70]} | {name['does'][:70]}")
    count = lambda f: sum(map(f, table.values()))
    both = count(lambda t: where(t) and does(t))
    ok.append(both >= key["all"] / 2)
    print(f"Hold by themselves: where {count(where)}, does {count(does)}, both {both}, of {key['all']} cells ({len(table)} testable)")
    print("-> " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok, 1)))


if __name__ == "__main__":
    {"collect": collect, "quiz": quiz, "judge": judge}[sys.argv[1]]()
