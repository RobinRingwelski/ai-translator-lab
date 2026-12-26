"""Do mixtures of all 896 numbers have a readable meaning in the middle rounds?

The human's first idea: a lot of equations with a lot of unknowns. A single number may mean
nothing, but the combination might. In 59 only 2 of 32 random cells in layers 8 to 15 could be
named (seen afterwards; 62 tests that again). In 61 adding up three cells did not help. Here a
combination is something else: what a word holds after 12 of the 24 rounds is 896 numbers, and a
MIXTURE is one weighted sum of all of them. For German and for topics such sums worked (02 to 07).

Different from 06 to 10, which also looked for ingredients without labels:
  per word instead of averaged over a sentence; after round 12 instead of 6; a mixture has to be
  found twice, in different articles, before it counts (08 failed on that); and the fakes are on
  about as often and as strongly as the real ones (in 10 the fakes got 80% right, so an easy fake
  proves little), next to single cells of the same rounds.

  search   8000 sentences of articles A. Many readings of the state are just a blur, about equally
           strong everywhere. We solve for 128 weighted sums that are the least like a blur: near
           nothing at most words, strong at a few, and not going together. Done twice, on two halves
           of the articles. "Found again" = the two solutions give the same reading (correlation
           >= 0.8, best partners of each other). Costs no names yet.
  collect  104 look-alike items, sheets from 2400 other sentences of A (those of 57):
             32 real      drawn at random from the mixtures found again
             32 fake      the same 128 ingredients, put together wrongly: 4 to 32 of them in equal
                          parts, by chance. Of 3000 such, the ones that are on about as often and
                          peak about as high as the real ones. All are equally strong over the text.
             32 cells     drawn at random, 4 from each of the layers 8 to 15
             8 controls   cells whose names passed twice: can this round find a name that is there?
           The same entrance for every kind: strongly on in >= 16 of the 2400 sentences, and the
           place in the text explains at most a quarter of its differences. Named is the side that
           reaches furthest, as in 59.
  quiz     the test of 57, 59 and 61, on 4800 sentences of articles B: 8 places where it is at least
           half its peak, 8 from its lowest half, at most two per article. Own description in one
           book, that of another item of the same kind in the other book. Four blind judges.
  score    marks them.

Known traps:
  - Words with giant numbers drowned everything in 08. The first two pieces of a text are left out,
    and in the search every word more than 5 times as large as usual.
  - Some of the 896 numbers are always far larger than the rest. Each is first divided by its own
    spread, so all count equally.
  - Only the place in the text: see the entrance.
  - Only the word itself: not forbidden (a cell for "the" counts too) but counted, per kind: the
    same word at >= 6 of the 8 places, or a plain rule ("a number") that does as well as the name.

"Gain" = pieces judged right with the right description minus with a wrong one, as in 61.
Rules, fixed before the first run (Qwen only):
  1. There is something to name: >= 32 mixtures are found again and pass the entrance, and the fakes
     are a fair match (typical difference: on at most 2 times as often or seldom, peak at most 1.5
     times as high or low). Checked before any helper is asked. If not: stop.
  2. The round works: >= 5 of the 8 controls hold (>= 13 of 16, and more than the wrong name).
  3. The mixtures can be described, the bar of 57: right >= 75%, >= 15 points above wrong, 95%
     margin above 0.
  4. Better than cells of the same rounds: gain >= 10 points higher, 95% margin above 0.
  5. Better than fakes: gain >= 10 points higher, 95% margin above 0.

What each outcome means:
  2 not true            NO ANSWER, whatever the rest says.
  3, 4 and 5 true       CLEARLY BETTER: the middle is not empty, single cells were the wrong place
                        to look. Next: repeat on new texts, then push them.
  4 and 5 true, 3 not   IN BETWEEN: better, but as a group not good enough to read.
  5 true, 4 not         IN BETWEEN: the search finds something, but it is not shown to be easier to
                        read than a cell.
  5 not true, 4 true    NO BETTER by our idea: sums are easier than cells, but wrong sums as well,
                        so it is not the search that finds the meaning.
  4 and 5 not true      NO BETTER: not shown. Then neither the cells nor this kind of mixture
                        makes the middle readable.
If 62 finds that the middle is not harder after all (or 8 or more of the 32 cells hold here), rules 4
and 5 stay as they are, because the cells are drawn anew here. Only the story changes: mixtures are then
not the key to a locked middle, at most a better way of reading than cells.
Also reported, no rule: how many of each kind hold; how many of those are only one word.

Does NOT show, whatever comes out: that the AI uses a mixture. Pushing it or taking it out, and asking
blind judges whether the next words change as the description says, needs a round of helpers of its own.
Left out, it is the next step for mixtures that hold. Also not: anything about other rounds (an early or
late one did not fit in the limit for helpers), other ways of searching, or the part of the numbers that
the 128 leave out (we print how much). With 32 of each, differences under about 10 points will not show.
This way of unmixing exists already (independent component analysis); we wrote our own short version.

Run from the project folder (search and collect need the graphics card):
    .venv/Scripts/python.exe experiments/63_mixtures_in_the_middle.py search|collect|quiz|score
"""

import importlib
import json
import random
import sys

import torch

from cool import rest
from lab import START, device, layers, model
from which_model import SAVES

r59 = importlib.import_module("59_random_cells")
again = importlib.import_module("58_second_test_of_the_names")
f, m, b = again.f, again.m, again.b

STAGE, MIXTURES, SAME, GIANT = 12, 128, 0.8, 5
SEARCH_ON, JUDGE_ON, POOL, PARTS_OF_A_FAKE = 8000, 4800, 3000, (4, 6, 8, 16, 32)
EACH, LAYERS, CONTROLS, CONTROLS_NEEDED = 32, range(8, 16), 8, 5
PLACE_LIMIT, OFTEN, HIGH, LEAST = 0.25, 2, 1.5, 24
KINDS = "real", "fake", "cell", "control"
PIECES, NEEDED, LONGEST, NAMERS = f.PIECES, f.NEEDED, f.LONGEST, 3
FOUND, PLACE, KEY = SAVES / "mixtures_63.pt", SAVES / "items_63.pt", SAVES / "quiz63_key.json"
SHEETS, BOOKS = SAVES / "sheets_63", SAVES / "quiz_63"
# The same words as in 59, but "pattern", because not all are cells.
NAMER = r59.NAMER.replace("cells", "patterns").replace("cell", "pattern")
JUDGE = r59.JUDGE.replace("cells", "patterns").replace("cell", "pattern")


# --- tools -------------------------------------------------------------------------------------

@torch.no_grad()
def held(rows, change=lambda h: h):
    """What every word holds after STAGE rounds: [place, 896] (or what `change` makes of it), and the places, as in over_text."""
    out, places, got = [], [], []
    handle = layers[STAGE].register_forward_pre_hook(lambda _m, args: got.append(args[0]))
    model.model.layers = layers[: STAGE + 1]
    try:
        for at in range(0, len(rows), 16):
            some = rows[at : at + 16]
            longest = max(map(len, some))
            ids = torch.tensor([r + [START] * (longest - len(r)) for r in some], device=device)
            real = torch.tensor([[2 <= j < len(r) for j in range(longest)] for r in some], device=device)
            got.clear()
            model.model(ids, use_cache=False)
            out.append(change(got[0][real]).cpu())
            places += [(at + i, j) for i, j in real.nonzero().tolist()]
            rest()
    finally:
        model.model.layers = layers
        handle.remove()
    return torch.cat(out), places


def unmix(x, many, seed, rounds=300):
    """Weighted sums of all numbers that are least like a blur. x = [place, number].
    Returns the middle, the weights [mixture, number], and which share of the differences they can see."""
    n, mid, spread = len(x), x.mean(0), x.std(0).clamp(min=1e-6)
    z = (x - mid) / spread  # every number counts equally, also the few that are always huge
    size, way = torch.linalg.eigh((z.T @ z / n).double())
    size, way = size[-many:], way[:, -many:]
    white = (way / size.sqrt()).float()
    y = z @ white
    apart = lambda w: (lambda u, _, v: u @ v)(*torch.linalg.svd(w, full_matrices=False))
    w = apart(torch.randn(many, many, generator=torch.Generator().manual_seed(seed)).to(x.device))
    for _ in range(rounds):
        total, slope = torch.zeros_like(w), torch.zeros(many, device=x.device)
        for part in y.split(50000):
            g = (part @ w.T).tanh()  # tanh: a single extreme word cannot decide
            total += g.T @ part
            slope += (1 - g**2).sum(0)
        new = apart(total / n - (slope / n)[:, None] * w)
        still = (new * w).sum(1).abs().min().item()
        w = new
        if still > 1 - 1e-5:
            break
    return mid, w @ white.T / spread, (size.sum() / len(mid)).item()


def found_again(one, two):
    """Readings of two searches at the same places: which of `one` have a partner in `two` that is mutual and alike enough."""
    unit = lambda y: (lambda c: c / c.norm(dim=0))(y - y.mean(0))
    alike = (unit(one).T @ unit(two)).abs()
    best = alike.argmax(1)
    return [i for i in range(len(best)) if alike[i, best[i]] >= SAME and alike[:, best[i]].argmax() == i], alike.amax(1)


def traits(x):
    """Per column: the side that reaches furthest, middle and peak on that side, how often on, and how high the peak is."""
    up, low = x.topk(10, 0).values.mean(0), (-x).topk(10, 0).values.mean(0)
    mid = x.median(0).values
    sign = torch.where(up - mid >= low + mid, 1.0, -1.0)
    mid, peak = mid * sign, torch.where(sign > 0, up, low)
    often = (x * sign >= (mid + peak) / 2).float().mean(0)
    return {"sign": sign, "mid": mid, "peak": peak, "often": often, "high": (peak - mid) / x.std(0).clamp(min=1e-9)}


def by_place(x, where):
    """Per column: the share of the differences that the place in the text explains. where = [place in the text]."""
    where = torch.tensor(where)
    count = torch.bincount(where).clamp(min=1).to(x.dtype)
    x = x - x.mean(0)
    mean = torch.zeros(len(count), x.shape[1], dtype=x.dtype).index_add_(0, where, x) / count[:, None]
    return (count[:, None] * mean**2).sum(0) / (x**2).sum(0).clamp(min=1e-9)


def let_in(x, places):
    """The entrance, the same for every kind. x = [place, column], in any direction."""
    t = traits(x)
    fine = (by_place(x, [j for _, j in places]) <= PLACE_LIMIT) & (t["peak"] > t["mid"])
    row = torch.tensor([r for r, _ in places])
    on = x * t["sign"] >= (t["mid"] + t["peak"]) / 2
    return [bool(fine[k]) and len(row[on[:, k]].unique()) >= NEEDED for k in range(x.shape[1])], t


def wrong_recipes(many, found, rng):
    """[many, mixture]: a few of the found mixtures in equal parts, by chance. As strong over the text as one real one."""
    out = torch.zeros(many, MIXTURES)
    for k in range(many):
        few = rng.choice([n for n in PARTS_OF_A_FAKE if n <= len(found)])
        for i in rng.sample(found, few):
            out[k, i] = rng.choice((-1, 1)) / few**0.5
    return out


def nearest(real, pool, fine):
    """For every real one a fake that is on about as often and peaks about as high. None twice. Also both differences, as factors."""
    gap = {k: (real[k][:, None].log() - pool[k][None].log()).abs() for k in ("often", "high")}
    total = gap["often"] + gap["high"]
    total[:, ~torch.tensor(fine)] = float("inf")
    out = [None] * len(total)
    for _ in out:
        i, j = divmod(total.argmin().item(), total.shape[1])
        assert total[i, j] < float("inf"), "too few fakes"
        out[i] = j
        total[i], total[:, j] = float("inf"), float("inf")
    return out, *(gap[k][range(len(out)), out].median().exp().item() for k in ("often", "high"))


def swap(items, names, rng):
    """Per kind: the right description in book 0 for one half, in book 1 for the other; wrong ones come from the same half."""
    wrong, book = {}, {}
    for kind in KINDS:
        mine = [k for k, i in enumerate(items) if i["kind"] == kind]
        rng.shuffle(mine)
        for side, half in enumerate((mine[: len(mine) // 2], mine[len(mine) // 2 :])):
            for _ in range(20000):
                rng.shuffle(half)
                pairs = list(zip(half, half[1:] + half[:1]))
                if all(a != z and names[items[a]["id"]].lower() != names[items[z]["id"]].lower() for a, z in pairs):
                    break
            else:
                raise SystemExit(f"Cannot swap the descriptions of kind {kind}: too many are the same.")
            wrong |= dict(pairs)
            book |= {k: side for k in half}
    return wrong, book


def above(one, two):
    """How much higher the first group is on average, with its 95% margin, drawing from both groups."""
    g, average = torch.Generator().manual_seed(0), []
    for some in (one, two):
        x = torch.tensor(some, dtype=torch.double)
        average.append((x.mean().item(), x[torch.randint(len(x), (4000, len(x)), generator=g)].mean(1)))
    return average[0][0] - average[1][0], *(average[0][1] - average[1][1]).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()


def outcome(works, described, cells, fakes):
    if not works:
        return "NO ANSWER: the round could not even find the names we know"
    if cells and fakes:
        return "CLEARLY BETTER" if described else "IN BETWEEN: better, but as a group not good enough to read"
    if fakes:
        return "IN BETWEEN: the search finds something, but not shown to be easier to read than a cell"
    if cells:
        return "NO BETTER by our idea: wrong sums are not shown to be worse, so it is not the search"
    return "NO BETTER: not shown to be better than cells or fakes"


# --- the experiment ----------------------------------------------------------------------------

def fresh_text(half, many, seed):
    """[(row, article)] from articles A (0) or B (1), none of the sentences of 57, none twice."""
    seen, out = {tuple(r) for side in torch.load(SAVES / "cells_54.pt")["rows"] for r in side}, []
    everything = importlib.import_module("08_ordinary_text").sentences()
    random.Random(seed).shuffle(everything)
    for a, t in everything:
        if a % 2 == half and "<unk>" not in t and len(out) < many:
            r = b.rows_of([t])[0][:48]
            if len(r) >= 12 and tuple(r) not in seen:
                seen.add(tuple(r))
                out.append((r, a))
    return sorted(out, key=lambda t: len(t[0]))


def search():
    text = fresh_text(0, SEARCH_ON, 630)
    x, places = held([r for r, _ in text])
    size = x.norm(dim=1)
    keep = size <= GIANT * size.median()
    number = {a: i for i, a in enumerate(sorted({a for _, a in text}))}
    side = torch.tensor([number[text[r][1]] % 2 for r, _ in places])
    print(f"{len(x):,} words, {(~keep).sum()} giants left out. The largest of the 896 numbers is {x.std(0).max() / x.std(0).median():.0f} times as spread out as the usual one")
    two = [unmix(x[keep & (side == h)].to(device), MIXTURES, seed=h) for h in (0, 1)]
    readings = [((x[keep].to(device) - mid) @ w.T).cpu() for mid, w, _ in two]
    good, alike = found_again(*readings)
    torch.save({"mid": two[0][0].cpu(), "weights": two[0][1].cpu(), "again": good, "alike": alike}, FOUND)
    print(f"The {MIXTURES} can see {two[0][2]:.0%} of the differences (every number counted equally). Found again: {len(good)}")
    print(f"-> {'go on with collect' if len(good) >= EACH else f'rule 1 NOT true: fewer than {EACH}. We stop here.'}")


def collect():
    s, rng = torch.load(FOUND), random.Random(63)
    if len(s["again"]) < EACH:
        raise SystemExit("-> rule 1 NOT true. We stop here.")
    read = lambda h: (h - s["mid"].to(h.device)) @ s["weights"].to(h.device).T
    rows = torch.load(SAVES / "cells_54.pt")["rows"][0]
    basis, places = held(rows, read)
    fine, t = let_in(basis, places)
    good = [i for i in s["again"] if fine[i]]
    print(f"{len(good)} of the {len(s['again'])} mixtures found again pass the entrance")
    if len(good) < EACH:
        raise SystemExit("-> rule 1 NOT true. We stop here.")
    real = rng.sample(good, EACH)
    recipes = torch.zeros(EACH, MIXTURES)
    recipes[range(EACH), real] = 1

    pool, parts, ok = wrong_recipes(POOL, s["again"], rng), [], []
    for some in pool.split(100):
        a, z = let_in(basis @ some.T, places)
        ok, parts = ok + a, parts + [z]
    pool_traits = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    chosen, often, high = nearest({k: v[real] for k, v in t.items()}, pool_traits, ok)
    print(f"Fakes against real ones, typical difference: how often on, factor {often:.2f}; height of the peak, factor {high:.2f}. Made of {sorted((pool[chosen] != 0).sum(1).tolist())} parts")
    if often > OFTEN or high > HIGH:
        raise SystemExit("-> rule 1 NOT true: these fakes are no fair match. Nothing was named; the design has to change.")
    print("-> rule 1 true")
    recipes = torch.cat([recipes, pool[chosen]])

    known = r59.known()
    old = set(known) | set(r59.draw(known)[0])
    width = layers[0].mlp.down_proj.in_features
    drawn = [(n, c) for n in LAYERS for c in rng.sample([c for c in range(width) if (n, c) not in old], 16)]
    controls = rng.sample(sorted(known), CONTROLS)
    values, where = b.over_text(rows, drawn + controls)
    assert where == places
    fine, _ = let_in(values, places)
    cells = []
    for n in LAYERS:  # in the order of the draw
        some = [k for k, c in enumerate(drawn) if c[0] == n and fine[k]][: EACH // len(LAYERS)]
        assert len(some) == EACH // len(LAYERS), f"too few cells of layer {n} pass the entrance"
        cells += some
    print(f"Of {len(drawn)} cells drawn, {sum(fine[: len(drawn)])} pass the entrance; the first of every layer are used")
    use = cells + list(range(len(drawn), len(values.T)))
    names = [(drawn + controls)[k] for k in use]

    text = fresh_text(1, JUDGE_ON, 631)
    new = [r for r, _ in text]
    other, spots = held(new, read)
    other_cells, where = b.over_text(new, names)
    assert where == spots
    sides = torch.cat([basis @ recipes.T, values[:, use]], 1), torch.cat([other @ recipes.T, other_cells], 1)
    kinds = ["real"] * EACH + ["fake"] * EACH + ["cell"] * EACH + ["control"] * CONTROLS
    t = traits(sides[0])
    sign = t["sign"].clone()
    for k, c in enumerate(names[EACH:], 3 * EACH):
        sign[k] = known[c]  # the side that has the tested name
    sides = [x * sign for x in sides]
    items = [{"kind": kind, "what": what} for kind, what in zip(kinds, real + chosen + names)]
    # Every helper gets about equally many of each kind.
    for number, item in zip(rng.sample(range(1, len(items) + 1), len(items)), items):
        item["id"] = f"P{number:03}"
    for kind in KINDS:
        mine = [i for i in items if i["kind"] == kind]
        for n, item in enumerate(rng.sample(mine, len(mine))):
            item["helper"] = (n + KINDS.index(kind)) % NAMERS
    torch.save({"items": items, "recipes": recipes, "rows": [rows, new], "article": [a for _, a in text], "sides": [(sides[0], places), (sides[1], spots)]}, PLACE)
    write_sheets()


def write_sheets():
    s, rng, sheets = torch.load(PLACE), random.Random(632), [[] for _ in range(NAMERS)]
    (values, places), rows = s["sides"][0], s["rows"][0]
    for k, item in sorted(enumerate(s["items"]), key=lambda t: t[1]["id"]):
        x = values[:, k]
        mid, peak = m.scale(x)
        wide = m.strong(x, places, mid, peak, rng, 11)
        top, seen = [], {places[i][0] for i in wide}
        for i in x.topk(min(200, len(x))).indices.tolist():
            if places[i][0] not in seen and len(top) < 5:
                seen.add(places[i][0])
                top.append(i)
        away = rng.sample(x.argsort().tolist()[: len(x) // 2], 3)
        line = lambda i: f" {min(1, max(0, (x[i].item() - mid) / (peak - mid))):4.0%} {b.piece(rows[places[i][0]], places[i][1], 12)}"
        sheets[item["helper"]].append(f"=== pattern {item['id']}\n" + "\n".join(map(line, top + wide + away)))
    for part, lines in enumerate(sheets):
        folder = SHEETS / str(part)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "task.txt").write_text(NAMER, encoding="utf-8")
        (folder / "sheet.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print(f"Sheets for {NAMERS} helpers in {SHEETS}: {', '.join(str(len(x)) for x in sheets)} patterns")


def all_names():
    out = {}
    for part in range(NAMERS):
        out |= json.loads((SHEETS / str(part) / "names.json").read_text(encoding="utf-8"))
    return out


def quiz():
    s, names, rng = torch.load(PLACE), all_names(), random.Random(633)
    items, (values, places), (old, old_places) = s["items"], s["sides"][1], s["sides"][0]
    assert {i["id"] for i in items} == set(names), "every pattern on the sheets needs a description"
    long = [i for i, x in names.items() if not 0 < len(x.split()) <= LONGEST]
    assert not long, f"descriptions of more than {LONGEST} words: {long}"
    article, usable = [s["article"][r] for r, _ in places], []
    word = lambda rows, p: b.spell(rows[p[0]][p[1]])
    for k, item in enumerate(items):
        x, first = values[:, k], old[:, k]
        mid, peak = m.scale(first)
        on = again.spread(m.strong(x, places, mid, peak, rng, 10**9), article, set(), PIECES)
        low = x.argsort().tolist()[: len(x) // 2]
        off = again.spread(rng.sample(low, min(2000, len(low))), article, set(), PIECES)
        if len(on) < PIECES or len(off) < PIECES:
            print(f"{item['id']} ({item['kind']}): only {len(on)} strong places in B, cannot be tested and counts as not holding")
            continue
        # the best plain rule, picked on the text of the sheets
        strong_a = m.strong(first, old_places, mid, peak, rng, 200)
        rule = r59.plain_rule([word(s["rows"][0], old_places[i]) for i in strong_a],
                              [word(s["rows"][0], old_places[i]) for i in rng.sample(first.argsort().tolist()[: len(first) // 2], min(200, len(first) // 2))])
        both = [(places[i], 1) for i in on] + [(places[i], 0) for i in off]
        rng.shuffle(both)
        words = [word(s["rows"][1], p) for p, _ in both]
        spelled = [w.strip().lower() for w, (_, t) in zip(words, both) if t]
        usable.append({"id": item["id"], "kind": item["kind"], "truth": [t for _, t in both],
                       "same word": max(map(spelled.count, spelled)), "plain": sum(p == t for p, (_, t) in zip(r59.fits(rule, words), both)),
                       "lines": "\n".join(f"{i + 1}. {b.piece(s['rows'][1][r], j)}" for i, ((r, j), _) in enumerate(both))})
    wrong, right_book = swap(usable, names, rng)
    order, books, key, turn = rng.sample(range(len(usable)), len(usable)), {}, [], dict.fromkeys(KINDS, 0)
    for number, k in enumerate(order):
        item = usable[k]
        half = turn[item["kind"]] % 2  # two judges per book, each with about equally many of each kind
        turn[item["kind"]] += 1
        for book in (0, 1):
            name = names[usable[k if right_book[k] == book else wrong[k]]["id"]]
            books.setdefault(f"{book}{half}", []).append(f"## Item {number}\nDescription: {name}\n{item['lines']}")
        key.append({**{a: z for a, z in item.items() if a != "lines"}, "right with": right_book[k]})
    for name, lines in books.items():
        folder = BOOKS / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "task.txt").write_text(JUDGE, encoding="utf-8")
        (folder / "book.txt").write_text("\n\n".join(lines), encoding="utf-8")
    KEY.write_text(json.dumps({"all": {kind: sum(i["kind"] == kind for i in items) for kind in KINDS}, "items": key}), encoding="utf-8")
    print(f"{len(usable)} of {len(items)} can be tested. Books for four judges in {BOOKS}")


def score():
    key, names, said = json.loads(KEY.read_text(encoding="utf-8")), all_names(), []
    for book in (0, 1):
        a = {}
        for half in (0, 1):
            a |= json.loads((BOOKS / f"{book}{half}" / "answers.json").read_text(encoding="utf-8"))
        assert set(a) == {str(i) for i in range(len(key["items"]))} and all(1 <= n <= 2 * PIECES for x in a.values() for n in x)
        said.append([[int(i + 1 in a[str(n)]) for i in range(2 * PIECES)] for n in range(len(a))])
    kind = {k: [] for k in KINDS}
    for v, (right, wrong) in zip(key["items"], m.marks(key["items"], said)):
        kind[v["kind"]].append({**v, "right": right, "wrong": wrong, "gain": (right - wrong) / 2 / PIECES, "holds": right >= 13 and right > wrong})
    for k in KINDS:
        print(f"\n{k}")
        for v in sorted(kind[k], key=lambda v: -v["right"]):
            print(f"  {'holds' if v['holds'] else '  -  '} {v['right']:2}/16 (wrong {v['wrong']:2}, plain rule {v['plain']:2}, same word {v['same word']} of 8) {names[v['id']]}")
    print()
    share = lambda some, what: sum(v[what] for v in some) / len(some) / 2 / PIECES
    for k, some in kind.items():
        if some:
            hold = [v for v in some if v["holds"]]
            low, high = r59.wilson(len(hold), key["all"][k])
            only = sum(v["same word"] >= 6 or v["plain"] >= v["right"] for v in hold)
            print(f"{k}: right {share(some, 'right'):.1%}, wrong {share(some, 'wrong'):.1%}; {len(hold)} of {key['all'][k]} hold (margin {low:.0%} to {high:.0%}), {only} of those only one word or a plain rule; wrong names that reach 13: {sum(v['wrong'] >= 13 for v in some)}")
    if min(len(kind[k]) for k in KINDS[:3]) < LEAST:
        return print(f"-> Fewer than {LEAST} of a kind could be tested: this run cannot answer the question.")
    gain = {k: [v["gain"] for v in some] for k, some in kind.items()}
    ok = [sum(v["holds"] for v in kind["control"]) >= CONTROLS_NEEDED]
    for title, other, bar in (("a wrong description", [0.0], 0.15), ("the cells of the same rounds", gain["cell"], 0.10), ("the fakes", gain["fake"], 0.10)):
        average, low, high = above(gain["real"], other)
        ok.append(average >= bar - 1e-9 and low > 0)
        print(f"Real mixtures above {title}: {average:+.1%} (margin {low:+.1%} to {high:+.1%})")
    ok[1] = ok[1] and share(kind["real"], "right") >= 0.75
    print("-> rule 1 true, " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok, 2)))
    print("-> " + outcome(*ok))
    if sum(v["holds"] for v in kind["cell"]) >= EACH / 4:
        print("   Note: a quarter or more of the cells hold here, so the middle is not locked for cells.")


if __name__ == "__main__":
    {"search": search, "collect": collect, "quiz": quiz, "score": score}[sys.argv[1]]()
