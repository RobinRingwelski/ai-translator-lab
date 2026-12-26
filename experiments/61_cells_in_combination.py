"""Do cells that nobody could describe get a readable meaning in combination?

The human's first idea: a single number may mean nothing, but the combination might. In 57,
73 of 108 cells had no description that held. Each of those (a "start" cell) gets company here.

A combination, in the simplest form that could work: THREE cells that tend to be on together.
Every cell counts from 0 (its middle) to 1 (its peak, never more), and the combination is the
average of the three. So one cell alone can never bring more than a third.

  collect  looks for the company in ALL 116,736 cells, on articles A only: the 15 that go up and
           down most with the start cell, then the best two of them that also go with each other.
           All three pairs need a correlation of at least 0.2. No cell that already has a tested
           name, and no cell twice. 21 start cells, drawn at random from those with company.
           FAKES: the same 63 cells dealt out again, so that no two in a fake belong together
           (correlation at most 0.1). Of the deals we try, the one where the fakes are on most
           nearly as often as the real ones. So size, cells and smoothness are the same. Only who is with
           whom differs.
           Then 105 sheets: 21 real, 21 fake, and the 63 cells alone. They look the same and have
           a meaningless number. Three helpers write at most 10 words for each. Every helper gets
           about equally many of each kind, and never a combination together with its own cells.
  quiz     the test of 57 for all 105: 8 places where it is at least half its peak, 8 from its
           lowest half. Sentences from articles B that no one has named or tested these with
           (as in 58, at most two places per article). Every description once at its own item,
           once at another of the same kind that shares no cells with it. Four blind judges.
  score    marks them.

"Gain" = pieces judged right with the right description minus with a wrong one. A vague text that
fits everything has no gain, so common words alone do not help.

Rules, fixed before the first run (Qwen only):
  1. The company is real: in B the cells of a combination still go together at least half as much
     as in A (average correlation). Checked before any helper is asked. Not true, or fewer than 15
     start cells with company: we stop. Then this way of combining finds nothing to describe.
  2. Combinations can be described, the bar of 57: right >= 75%, >= 15 points above wrong, 95%
     margin above 0.
  3. Better than fakes: gain >= 10 points higher, 95% margin above 0.
  4. Better than their own cells: gain >= 10 points above the average of the three, margin above 0.
  5. Better than their BEST own cell: margin above 0. The best is chosen on one half of the
     pieces and marked on the other half, and the other way round, so that luck does not choose.
Margins draw whole families (a combination, its fake, its three cells).

What each outcome means, first match counts:
  - 3 not true: not shown to be better than cells thrown together. We make no claim for this form
    of combination.
  - 4 not true: not shown to be better than its cells one by one. Perhaps they mostly say the same.
    (In both cases the margin tells whether "no better" is likely, or whether 21 is too few to see it.)
  - 5 not true: in between. Better than most of its cells, but we cannot tell it from one cell
    in it that is readable alone. No claim that combinations carry meaning of their own.
  - 3, 4, 5 true, 2 not: in between. Combining helps, but not enough to read them.
  - all true: clearly better. Combinations are the better thing to describe. Repeat on new ones.
Also reported, no rule: how many of each kind get >= 13 of 16; how many combinations hold while
none of their cells does, next to the same count for the fakes; how often the 8 places are simply
the same word; how many of the 73 have company at all.

Does NOT show, whatever comes out: that the AI uses the combination (that needs switching off all
three together against one by one, a separate experiment); anything about larger groups, other ways
to combine, or the cells without company. With 21 families only differences of about 10 points or
more can be seen. "Not shown" is not "not there".
Grouping cells that are on together exists already elsewhere; we made our own simple version.

Run from the project folder (only collect needs the graphics card):
    .venv/Scripts/python.exe experiments/61_cells_in_combination.py collect|quiz|score
"""

import importlib
import json
import random
import sys

import torch

from cool import rest
from lab import START, STAGES, device, layers, model
from which_model import SAVES

again = importlib.import_module("58_second_test_of_the_names")
f, m, b = again.f, again.m, again.b

SIZE, FAMILIES, LEAST, COMPANY, TOGETHER, APART = 3, 21, 15, 15, 0.2, 0.1
PIECES, NEEDED, LONGEST, SENTENCES = f.PIECES, f.NEEDED, f.LONGEST, again.SENTENCES
PLACE, SEARCH, KEY = SAVES / "cells_61.pt", SAVES / "company_61.pt", SAVES / "quiz61_key.json"
SHEETS, BOOKS = SAVES / "sheets_61", SAVES / "quiz_61"

NAMER = f"""sheet.txt has a number of patterns inside an AI. For each you see pieces of text. The pattern reacts at
the word between [[ ]]; the AI has not seen what comes after it. The percentage says how strongly it is on:
100% is its usual peak. The last three lines of each are places where it is off.
Describe in at most {LONGEST} words WHEN the pattern is on, so that someone who sees only your words can
pick out new places. It may be about the word itself, what came before, or the subject. Say what most
of the strong places share. If you see nothing, give your best guess anyway. Use only sheet.txt.
Write names.json next to it: {{"P001": "description", ...}} with every pattern in the sheet.
"""
JUDGE = f"""book.txt has a number of items. Each has a description of when something is on, and {2 * PIECES} numbered pieces of
text. For every piece: is it on at the word between [[ ]], going by the description? What comes after
that word is not known. Some descriptions may fit few pieces or none. Judge every item by itself and use only book.txt.
Write answers.json next to it: {{"0": [1, 4, 7], ...}} with, for every item, the numbers of the pieces where it is on.
"""


# --- tools -------------------------------------------------------------------------------------

def strength(x, mid, peak):
    """0 = the middle or below, 1 = the peak or above."""
    return ((x - mid) / (peak - mid)).clamp(0, 1)


def sentences_on(x, places):
    """In how many different sentences it is at least half as strong as its peak."""
    mid, peak = m.scale(x)
    return len({places[i][0] for i in (x >= mid + (peak - mid) / 2).nonzero()[:, 0].tolist()}) if peak > mid else 0


@torch.no_grad()
def company(rows, starts):
    """[start cell, layer, cell]: the correlation of every cell in the AI with these strengths [place, start cell]."""
    starts = (starts - starts.mean(0)).to(device)
    at, total, square, both = 0, 0, 0, 0
    for first in range(0, len(rows), 16):
        some = rows[first : first + 16]
        longest = max(map(len, some))
        ids = torch.tensor([r + [START] * (longest - len(r)) for r in some], device=device)
        real = torch.tensor([[2 <= j < len(r) for j in range(longest)] for r in some], device=device)  # the same places as over_text
        here, got, handles = starts[at : at + real.sum().item()], {}, []

        def hook(n):
            def look(_m, args):
                x = args[0][real].float()
                got[n] = x.sum(0).double(), (x**2).sum(0).double(), (here.T @ x).double()
            return look

        for n, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(n)))
        try:
            model.model(ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        at += len(here)
        total, square = total + torch.stack([got[n][0] for n in range(STAGES)]), square + torch.stack([got[n][1] for n in range(STAGES)])
        both = both + torch.stack([got[n][2] for n in range(STAGES)], 1)
        rest()
    assert at == len(starts)
    spread = (square - total**2 / at).clamp(min=1e-12).sqrt()
    return (both / spread / starts.double().norm(dim=0)[:, None, None]).float().cpu()


def find_trios(starts, options, corr, fine, enough):
    """Per start cell its best two companions. No cell twice. corr[a, b], fine[a]; enough(trio) = on often enough together."""
    used, out = set(), []
    for s in starts:
        if s in used or not fine[s]:
            continue
        some = [o for o in options[s] if o not in used and o != s and fine[o] and corr[s, o] >= TOGETHER]
        pairs = [(corr[s, a] + corr[s, c] + corr[a, c], a, c) for i, a in enumerate(some) for c in some[i + 1 :] if corr[a, c] >= TOGETHER]
        for _, a, c in sorted(pairs, reverse=True):
            if enough((s, a, c)):
                out.append((s, a, c))
                used |= {s, a, c}
                break
    return out


def deal_again(cost, rng, tries=20, steps=20000):
    """cost[i, a, c] for the fake with start cell i, first companion of family a, second of family c; inf = not allowed.
    Every companion once. Returns [(i, a, c)], as cheap as we can find, or None if there is no allowed deal."""
    many, best = len(cost), (float("inf"), None)
    table = [[[min(x, 1e6) for x in row] for row in side] for side in cost.tolist()]
    for _ in range(tries):
        deal = [rng.sample(range(many), many), rng.sample(range(many), many)]
        price = lambda i: table[i][deal[0][i]][deal[1][i]]
        for _ in range(steps):
            side, (i, j) = deal[rng.randrange(2)], rng.sample(range(many), 2)
            before = price(i) + price(j)
            side[i], side[j] = side[j], side[i]
            if price(i) + price(j) > before:
                side[i], side[j] = side[j], side[i]
        now = sum(map(price, range(many)))
        if now < best[0]:
            best = now, [(i, deal[0][i], deal[1][i]) for i in range(many)]
    return best[1] if best[0] < 1e6 else None


def value(item, side, scales):
    """How strongly an item is on at every place. side = [place, chosen cell], in the direction of each cell."""
    if item["kind"] == "cell":
        return side[:, item["cells"][0]]
    return torch.stack([strength(side[:, c], *scales[c]) for c in item["cells"]]).mean(0)


def make_items(many, fakes, rng):
    """Cells of family g are 3g, 3g+1, 3g+2. Every helper gets as many of each kind, and no combination with its own cells."""
    out = []
    for g in range(many):
        own = [SIZE * g + i for i in range(SIZE)]
        out.append({"kind": "real", "family": g, "cells": own, "helper": g % 3})
        out.append({"kind": "fake", "family": g, "cells": fakes[g], "helper": (g + 1) % 3})
        out += [{"kind": "cell", "family": g, "cells": [c], "helper": (g + 1 + (i + g // 3) % 2) % 3} for i, c in enumerate(own)]
    for number, item in zip(rng.sample(range(1, len(out) + 1), len(out)), out):
        item["id"] = f"P{number:03}"
    return out


def swap(items, names, rng):
    """Per kind: the right description in book 0 for one half, in book 1 for the other. Wrong ones come from the same half,
    share no cells and are not the same words. So no description is in a book twice."""
    wrong, book = {}, {}
    for kind in ("real", "fake", "cell"):
        mine = [k for k, i in enumerate(items) if i["kind"] == kind]
        rng.shuffle(mine)
        for side, half in enumerate((mine[: len(mine) // 2], mine[len(mine) // 2 :])):
            clash = lambda a, z: items[a]["family"] == items[z]["family"] or names[items[a]["id"]].lower() == names[items[z]["id"]].lower()
            for _ in range(20000):
                rng.shuffle(half)
                if not any(clash(a, z) for a, z in zip(half, half[1:] + half[:1])):
                    break
            else:
                raise SystemExit(f"Cannot swap the descriptions of kind {kind}: too many are the same.")
            wrong |= dict(zip(half, half[1:] + half[:1]))
            book |= {k: side for k in half}
    return wrong, book


def halves(truth):
    """Two halves of the pieces, each with as many places that are on as off."""
    on, off = [i for i, t in enumerate(truth) if t], [i for i, t in enumerate(truth) if not t]
    return on[::2] + off[::2], on[1::2] + off[1::2]


def best_cell(cells):
    """The gain of the best cell: chosen on one half, marked on the other. cells = [(truth, right marks, wrong marks)]."""
    gains = [[sum(r[i] - w[i] for i in h) / len(h) for h in halves(t)] for t, r, w in cells]
    out = []
    for choose, mark in ((0, 1), (1, 0)):
        top = max(g[choose] for g in gains)
        tied = [g[mark] for g in gains if g[choose] == top]
        out.append(sum(tied) / len(tied))
    return sum(out) / 2


def margin(x):
    """95% margin of the average, drawing whole families."""
    x = torch.tensor(x, dtype=torch.double)
    draws = x[torch.randint(len(x), (4000, len(x)), generator=torch.Generator().manual_seed(0))].mean(1)
    return draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()


def outcome(described, fakes, average, best):
    if not fakes:
        return "NO BETTER: not shown to be better than fakes"
    if not average:
        return "NO BETTER: not shown to be better than their own cells"
    if not best:
        return "IN BETWEEN: we cannot tell them from their best single cell"
    return "CLEARLY BETTER" if described else "IN BETWEEN: combining helps, but not enough to read them"


# --- the experiment ----------------------------------------------------------------------------

def collect():
    s, rng = torch.load(f.PLACE), random.Random(61)
    holds = {tuple(map(int, c.split("/"))) for c in f.passed()}
    named = holds | {(c["layer"], c["cell"]) for c in json.loads(f.PAGE.read_text(encoding="utf-8"))}
    index = [k for k, c in enumerate(s["signs"]) if c not in named]
    starts = [(*list(s["signs"].items())[k][0], list(s["signs"].values())[k]) for k in index]
    rows, (values, places) = s["rows"][0], s["sides"][0]
    if not SEARCH.exists():  # the search is the longest part, so it is kept
        x = [values[:, k] * c[2] for k, c in zip(index, starts)]
        torch.save(company(rows, torch.stack([strength(v, *m.scale(v)) for v in x], 1)), SEARCH)
    found = torch.load(SEARCH)
    for n, c in named:
        found[:, n, c] = 0
    options, keys = {}, {c: i for i, c in enumerate(starts)}
    for k, c in enumerate(starts):
        found[k, c[0], c[1]] = 0
        top = found[k].abs().flatten().topk(COMPANY).indices.tolist()
        some = [(*divmod(i, found.shape[2]), 1 if found[k].flatten()[i] > 0 else -1) for i in top]
        options[k] = [keys.setdefault(o, len(keys)) for o in some]
    every = list(keys)
    plain = sorted({c[:2] for c in every})
    raw, where = b.over_text(rows, plain)
    assert where == places
    column = {c: i for i, c in enumerate(plain)}
    x = raw[:, [column[c[:2]] for c in every]] * torch.tensor([float(c[2]) for c in every])
    scales = [m.scale(v) for v in x.T]
    fine = [peak > mid and sentences_on(v, places) >= NEEDED for v, (mid, peak) in zip(x.T, scales)]
    level = torch.stack([strength(v, mid, peak) if peak > mid else torch.zeros_like(v) for v, (mid, peak) in zip(x.T, scales)], 1)
    corr = torch.corrcoef(level.T).nan_to_num(0)
    for i, a in enumerate(every):  # one cell in two directions is still one cell
        for j, z in enumerate(every):
            if i != j and a[:2] == z[:2]:
                corr[i, j] = -1
    enough = lambda trio: sentences_on(level[:, list(trio)].mean(1), places) >= NEEDED
    order = rng.sample(range(len(starts)), len(starts))
    trios, taken = [], set()
    for t in find_trios(order, options, corr, fine, enough):
        if not taken & {every[c][:2] for c in t}:
            taken |= {every[c][:2] for c in t}
            trios.append(t)
    print(f"{len(trios)} of {len(starts)} start cells have company of their own")
    many = min(FAMILIES, len(trios) // 3 * 3)
    if many < LEAST:
        raise SystemExit(f"-> rule 1 NOT true: fewer than {LEAST}. We stop here.")
    chosen = [c for t in trios[:many] for c in t]
    x, level, corr, scales = x[:, chosen], level[:, chosen], corr[chosen][:, chosen], [scales[c] for c in chosen]
    pairs = lambda t: [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])]

    def share(t):
        """At which part of the places these cells together are at least half their peak."""
        v = level[:, t].mean(1)
        return (v >= sum(m.scale(v)) / 2).double().mean().item()

    own = [[SIZE * g + i for i in range(SIZE)] for g in range(many)]
    shares, cost = [share(t) for t in own], torch.full((many,) * 3, float("inf"))
    for i in range(many):
        for a in range(many):
            for c in range(many):
                t = [SIZE * i, SIZE * a + 1, SIZE * c + 2]
                if len({i, a, c}) == 3 and max(abs(corr[p].item()) for p in pairs(t)) <= APART and sentences_on(level[:, t].mean(1), places) >= NEEDED:
                    cost[i, a, c] = abs(torch.tensor(share(t) / shares[i]).log().item())
    deal = deal_again(cost, rng)
    if deal is None:
        raise SystemExit("There is no way to deal the cells again without some that belong together. Nothing was named; the design has to change.")
    fakes = [[SIZE * i, SIZE * a + 1, SIZE * c + 2] for i, a, c in deal]
    fresh = sorted(rng.sample(again.unused(s["rows"])[0], SENTENCES), key=lambda t: len(t[0]))
    article, fresh = [a for _, a in fresh], [r for r, _ in fresh]
    cells = [every[c] for c in chosen]
    other, spots = b.over_text(fresh, [c[:2] for c in cells])
    other = other * torch.tensor([float(c[2]) for c in cells])
    torch.save({"cells": cells, "scales": scales, "items": make_items(many, fakes, rng), "rows": [rows, fresh],
                "sides": [(x, places), (other, spots)], "article": article}, PLACE)
    seen = torch.corrcoef(torch.stack([strength(other[:, c], *scales[c]) for c in range(len(cells))])).nan_to_num(0)
    average = lambda table, some: sum(table[p].item() for t in some for p in pairs(t)) / len(some) / 3
    print(f"Go together, average correlation: real {average(corr, own):.2f} in A, {average(seen, own):.2f} in B; fakes {average(corr, fakes):.2f} and {average(seen, fakes):.2f}")
    print(f"On at this share of the places in A: real {sum(shares) / many:.2%}, fakes {sum(map(share, fakes)) / many:.2%}; one fake differs from its real one by a factor {torch.tensor([cost[d] for d in deal]).median().exp():.2f} (median)")
    if average(seen, own) < average(corr, own) / 2:
        raise SystemExit("-> rule 1 NOT true. We stop here.")
    print("-> rule 1 true")
    write_sheets()


def write_sheets():
    s, rng = torch.load(PLACE), random.Random(611)
    (side, places), rows, sheets = s["sides"][0], s["rows"][0], ([], [], [])
    for item in sorted(s["items"], key=lambda i: i["id"]):
        x = value(item, side, s["scales"])
        mid, peak = m.scale(x)
        wide = m.strong(x, places, mid, peak, rng, 11)
        top, seen = [], {places[i][0] for i in wide}
        for i in x.topk(min(200, len(x))).indices.tolist():
            if places[i][0] not in seen and len(top) < 5:
                seen.add(places[i][0])
                top.append(i)
        away = rng.sample(x.argsort().tolist()[: len(x) // 2], 3)
        # between 0 and 100%: only a single cell can go outside, and that would give it away
        line = lambda i: f" {min(1, max(0, (x[i].item() - mid) / (peak - mid))):4.0%} {b.piece(rows[places[i][0]], places[i][1], 12)}"
        sheets[item["helper"]].append(f"=== {item['id']}\n" + "\n".join(map(line, top + wide + away)))
    for part, lines in enumerate(sheets):
        folder = SHEETS / str(part)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "task.txt").write_text(NAMER, encoding="utf-8")
        (folder / "sheet.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print(f"Sheets for three helpers in {SHEETS}: {', '.join(str(len(x)) for x in sheets)} patterns")


def all_names():
    out = {}
    for part in range(3):
        out |= json.loads((SHEETS / str(part) / "names.json").read_text(encoding="utf-8"))
    return out


def quiz():
    s, names, rng = torch.load(PLACE), all_names(), random.Random(612)
    items, rows, (side, places) = s["items"], s["rows"][1], s["sides"][1]
    assert {i["id"] for i in items} == set(names) and all(0 < len(x.split()) <= LONGEST for x in names.values())
    article, usable = [s["article"][r] for r, _ in places], []
    for item in items:
        mid, peak = m.scale(value(item, s["sides"][0][0], s["scales"]))
        x = value(item, side, s["scales"])
        on = again.spread(m.strong(x, places, mid, peak, rng, 10**9), article, set(), PIECES)
        low = x.argsort().tolist()[: len(x) // 2]
        off = again.spread(rng.sample(low, min(2000, len(low))), article, set(), PIECES)
        if len(on) == len(off) == PIECES:
            both = [(places[i], 1) for i in on] + [(places[i], 0) for i in off]
            rng.shuffle(both)
            words = [b.spell(rows[r][j]).strip().lower() for (r, j), t in both if t]
            usable.append({**item, "truth": [t for _, t in both], "same word": max(map(words.count, words)),
                           "lines": "\n".join(f"{i + 1}. {b.piece(rows[r], j)}" for i, ((r, j), _) in enumerate(both))})
        else:
            print(f"{item['id']} ({item['kind']}): only {len(on)} strong places in B, cannot be tested and counts as not holding")
    wrong, right_book = swap(usable, names, rng)
    order, books = rng.sample(range(len(usable)), len(usable)), {}
    for number, k in enumerate(order):
        item = usable[k]
        # two judges per book: a combination and its own cells never go to the same one
        half = (item["family"] + (item["kind"] == "cell")) % 2
        for book in (0, 1):
            name = names[usable[k if right_book[k] == book else wrong[k]]["id"]]
            books.setdefault(f"{book}{half}", []).append(f"## Item {number}\nDescription: {name}\n{item['lines']}")
    for name, lines in books.items():
        folder = BOOKS / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "task.txt").write_text(JUDGE, encoding="utf-8")
        (folder / "book.txt").write_text("\n\n".join(lines), encoding="utf-8")
    key = [{**{a: z for a, z in usable[k].items() if a != "lines"}, "right with": right_book[k]} for k in order]
    KEY.write_text(json.dumps({"all": len(items), "items": key}), encoding="utf-8")
    print(f"{len(usable)} of {len(items)} can be tested. Books for four judges in {BOOKS}")


def score():
    key, names, said = json.loads(KEY.read_text(encoding="utf-8")), all_names(), []
    for book in (0, 1):
        a = {}
        for half in (0, 1):
            a |= json.loads((BOOKS / f"{book}{half}" / "answers.json").read_text(encoding="utf-8"))
        assert set(a) == {str(i) for i in range(len(key["items"]))} and all(1 <= n <= 2 * PIECES for x in a.values() for n in x)
        said.append(a)
    family = {}
    for number, v in enumerate(key["items"]):
        good = [[int((i + 1 in said[book][str(number)]) == bool(t)) for i, t in enumerate(v["truth"])] for book in (0, 1)]
        v["marks"] = v["truth"], good[v["right with"]], good[1 - v["right with"]]
        v["right"], v["wrong"] = sum(v["marks"][1]), sum(v["marks"][2])
        v["gain"] = (v["right"] - v["wrong"]) / len(v["truth"])
        v["holds"] = v["right"] >= 13 and v["right"] > v["wrong"]
        family.setdefault(v["family"], {}).setdefault(v["kind"], []).append(v)
    for g in sorted(family):
        print(f"\nFamily {g}")
        for kind in ("real", "cell", "fake"):
            for v in family[g].get(kind, []):
                print(f"  {kind} {'holds' if v['holds'] else '  -  '} {v['right']:2}/16 (wrong {v['wrong']:2}) {names[v['id']]}")
    print()
    for kind, title in (("real", "Combinations"), ("fake", "Fakes"), ("cell", "Single cells")):
        some = [v for v in key["items"] if v["kind"] == kind]
        share = lambda what: sum(v[what] for v in some) / len(some) / 2 / PIECES
        print(f"{title}: right {share('right'):.1%}, wrong {share('wrong'):.1%}; {sum(v['holds'] for v in some)} of {len(some)} hold, with a wrong description {sum(v['wrong'] >= 13 for v in some)}; the same word at {sum(v['same word'] for v in some) / len(some):.1f} of 8 places")
    cell_holds = {v["cells"][0]: v["holds"] for v in key["items"] if v["kind"] == "cell"}
    alone = lambda kind: sum(v["holds"] and not any(cell_holds.get(c, False) for c in v["cells"]) for v in key["items"] if v["kind"] == kind)
    print(f"Hold while none of their three cells does: {alone('real')} combinations, {alone('fake')} fakes")
    whole = [v for v in family.values() if len(v.get("real", [])) == len(v.get("fake", [])) == 1 and len(v.get("cell", [])) == SIZE]
    print(f"\nCompared: {len(whole)} families with everything tested")
    if len(whole) < LEAST:
        return print(f"-> Fewer than {LEAST}: this run cannot answer the question.")
    real = [v["real"][0]["gain"] for v in whole]
    against = {
        "a wrong description": real,
        "fakes": [r - v["fake"][0]["gain"] for r, v in zip(real, whole)],
        "the average of its own cells": [r - sum(c["gain"] for c in v["cell"]) / SIZE for r, v in zip(real, whole)],
        "its best cell": [r - best_cell([c["marks"] for c in v["cell"]]) for r, v in zip(real, whole)],
        "its best cell, chosen and marked on the same pieces (too strict, no rule)": [r - max(c["gain"] for c in v["cell"]) for r, v in zip(real, whole)],
    }
    ok = []
    for (title, x), bar in zip(against.items(), (0.15, 0.10, 0.10, 0, None)):
        average, (low, high) = sum(x) / len(x), margin(x)
        ok.append(bar is not None and average >= bar and low > 0)
        print(f"  above {title}: {average:+.1%} (margin {low:+.1%} to {high:+.1%})")
    ok[0] = ok[0] and sum(v["real"][0]["right"] for v in whole) / len(whole) / 2 / PIECES >= 0.75
    print("-> " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok[:4], 2)))
    print("-> " + outcome(*ok[:4]))


if __name__ == "__main__":
    {"collect": collect, "quiz": quiz, "score": score}[sys.argv[1]]()
