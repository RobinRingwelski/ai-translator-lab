"""Explain one prompt with small cells: which cells make "mat", and how much of it can we put into words?

Prompt, fixed beforehand: "The cat sat on the" (-> mat). If setting all cells at the last
word to their average takes away less than half of the chance of the answer, the answer is
not made by these cells and the next question of CURVE is used.

How much of the answer: score = log-chance of the answer. 0% = all cells at the last word
at their average, 100% = the real run. A set of cells gets its real values, the rest stays
average: the share is how far the score comes back. (The words before, the lookers and the
cells at earlier words are left as they are: their part is NOT explained here.)

  curve    for 10 prompts: the share of the 5, 10, 30 ... cells with the largest effect
           (helping or hindering), against equally active cells of the same layers.
  sheets   the 30 cells of the one prompt over text (articles A of 54). Claude writes
           data/cell_names_55.json with "where" and "does".
  quiz     as in 54, but DOES only at places where the cell moves >= 5% of the chance, and
           a name is never in the same book twice.
  judge    the rules.

Rules, fixed before the first run (Qwen only, one prompt):
  1. Few cells carry it: the 30 bring back >= 50% of the score, and >= 3 times as much
     as 30 equally active cells (average of 20 draws).
  2. The names hold: DOES, right names >= 75%, >= 15 points above wrong ones, margin > 0.
  3. The explanation: the cells that hold on both sides (where >= 13 of 16, does >= 7 of 8,
     both better than with a wrong name; untestable = does not hold) bring back >= 25%.
1 not true: spread over too many cells to list. 1 true, 3 not: few cells, but no words for them.

Run from the project folder:
    .venv/Scripts/python.exe experiments/55_explain_a_prompt.py curve|sheets|quiz|judge
"""

import importlib
import json
import random
import sys

import torch

from cool import rest
from lab import STAGES, device, layers, model
from which_model import SAVES

b = importlib.import_module("53_a_dictionary_of_cells")
c54 = importlib.import_module("54_names_for_what_cells_do")

CURVE = ["The cat sat on the", "The capital of France is", "Merry Christmas and a happy new", "She plays the piano and he plays the",
         "The largest planet in the solar system is", "He was so tired that he fell", "I would like a cup of",
         "The train arrived at the", "Bees make", "In winter it is very"]
MANY, SIZES, ON, LEAST = 30, (5, 10, 30, 100, 300, 1000), 8, 0.05
PLACE, NAMES = SAVES / "cells_55.pt", SAVES / "cell_names_55.json"


@torch.no_grad()
def with_all(ids, values):
    """The log-chances at the last word when every cell there gets the given value. values: [version, layer, cell]."""
    values, handles = values.to(device), []

    def hook(n):
        def f(_m, args):
            new = args[0].clone()
            new[:, -1] = values[:, n].to(new.dtype)
            return (new,)
        return f

    for n, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(n)))
    try:
        return model(torch.tensor([ids] * len(values), device=device), use_cache=False).logits[:, -1].log_softmax(-1)
    finally:
        for h in handles:
            h.remove()


def only(got, usual, sets):
    """Per set of cells: those at their real value, everything else at its average."""
    out = usual[None].repeat(len(sets), 1, 1)
    for v, some in zip(out, sets):
        if some:
            n, c = torch.tensor(list(some)).T
            v[n, c] = got[n, c]
    return out


def shares(ids, got, usual, answer, sets):
    """How much of the score of the answer comes back with only these cells. Also the log-chances themselves."""
    out = torch.cat([with_all(ids, only(got, usual, sets[i : i + 8])) for i in range(0, len(sets), 8)])
    none, real = with_all(ids, torch.stack([usual, got]))
    return ((out[:, answer] - none[answer]) / (real[answer] - none[answer])).tolist(), out, none, real


def ranked(ids, got, usual, slopes, answer, chance, many=300):
    """Cells by the size of their effect on the answer when switched off alone: the best `many` really tried, the rest estimated."""
    guess = (got - usual) * slopes
    order = [divmod(i, got.shape[1]) for i in guess.abs().flatten().argsort(descending=True)[: max(SIZES)].tolist()]
    real = torch.cat([chance[answer] - b.with_cells(ids, [{c: usual[c]} for c in order[i : i + 50]])[:, answer] for i in range(0, many, 50)]).tolist()
    tried = sorted(zip(order[:many], real), key=lambda x: -abs(x[1]))
    return [c for c, _ in tried] + order[many:], dict(tried)


def equally_active(got, usual, cells, rng):
    """For every cell another one of its layer that adds about as much (one of the 20 nearest)."""
    taken, out = set(cells), []
    for n, c in cells:
        away = (got[n] - usual[n]).abs() * layers[n].mlp.down_proj.weight.detach().norm(dim=0).cpu()
        near = [(n, i) for i in (away - away[c]).abs().argsort().tolist()[: 20 + len(cells) * 2] if (n, i) not in taken][:20]
        out.append(rng.choice(near))
        taken.add(out[-1])
    return out


def look(text):
    ids = b.rows_of((text,))[0]
    got, chance, slopes = b.cells_at_last(ids, slopes=True)
    return ids, got.cpu().float(), chance, slopes.cpu().float(), chance.argmax().item()


def curve():
    usual, rng, kept = torch.load(SAVES / "cells_54.pt")["usual"].float(), random.Random(55), None
    for text in CURVE:
        ids, got, chance, slopes, answer = look(text)
        order, effects = ranked(ids, got, usual, slopes, answer, chance)
        sets = [order[:k] for k in SIZES] + [equally_active(got, usual, order[:MANY], rng) for _ in range(20)]
        share, out, none, real = shares(ids, got, usual, answer, sets)
        other = sum(share[len(SIZES) :]) / 20
        print(f"{text!r} -> {b.spell(answer)!r} {real[answer].exp():.0%}; all cells average: {none[answer].exp():.1%}, top {b.spell(none.argmax().item())!r}")
        print("    " + ", ".join(f"{k}: {s:.0%}" for k, s in zip(SIZES, share)) + f" | {MANY} equally active: {other:.0%} | with only {MANY}: {out[SIZES.index(MANY)][answer].exp():.0%}, top {b.spell(out[SIZES.index(MANY)].argmax().item())!r}")
        if kept is None and none[answer].exp() < real[answer].exp() / 2:
            kept = {"text": text, "ids": ids, "got": got, "answer": answer, "cells": order[:MANY], "effects": effects, "share": share[SIZES.index(MANY)], "other": other}
            print("    ^ this one is explained")
        rest()
    signs = {c: 1 if kept["got"][c] > usual[c] else -1 for c in kept["cells"]}
    torch.save({**kept, "signs": signs, "usual": usual}, PLACE)


def sheets():
    s, old = torch.load(PLACE), torch.load(SAVES / "cells_54.pt")
    rows, usual, cells = old["rows"], s["usual"], s["cells"]
    s["sides"] = [b.over_text(r, cells) for r in rows]
    torch.save(s, PLACE)
    table = model.lm_head.weight.detach()
    centred, rng, lines = table - table.mean(0), random.Random(55), []
    values, places = s["sides"][0]
    for k, (n, c) in enumerate(cells):
        sign = s["signs"][n, c]
        x = values[:, k] * sign
        mid, peak = c54.scale(x)
        here = (s["got"][n, c].item() * sign - mid) / (peak - mid)
        wide = c54.strong(x, places, mid, peak, rng, 20)
        push = sign * (layers[n].mlp.down_proj.weight[:, c].detach() * model.model.norm.weight.detach()) @ centred.T
        words = lambda p: ", ".join(b.spell(i).strip() for i in p.topk(8).indices.tolist())
        lines.append(f"\n=== {n}/{c} here at {here:.0%} of its peak, effect on the answer {s['effects'][n, c]:+.2f} UP: {words(push)} DOWN: {words(-push)}")
        lines += [f" {(x[i] - mid) / (peak - mid):4.0%} {b.piece(rows[0][places[i][0]], places[i][1], 10)}" for i in wide[:11]]
        found = [(b.spell(rows[0][r][j]), c54.effect(rows[0][r][: j + 1], [(n, c)], usual)[0]) for r, j in (places[i] for i in wide)]
        for word, e in sorted(found, key=lambda x: -x[1][2])[:4]:
            lines.append(f"   off at [[{word}]] ({e[2]:.0%} moves): {c54.told(e)}")
        rest()
    (SAVES / "cell_sheets_55.txt").write_text("\n".join(lines), encoding="utf-8")


def swap_in_halves(many, rng):
    """Names are swapped among cells with the right name in the same book, so no name is in a book twice."""
    order = rng.sample(range(many), many)
    halves = order[: many // 2], order[many // 2 :]
    wrong = {a: z for half in halves for a, z in zip(half, half[1:] + half[:1])}
    return wrong, [0 if k in halves[0] else 1 for k in range(many)]


def quiz():
    s, names = torch.load(PLACE), json.loads(NAMES.read_text(encoding="utf-8"))
    rows, usual, signs = torch.load(SAVES / "cells_54.pt")["rows"][1], s["usual"], s["signs"]
    assert {f"{n}/{c}" for n, c in s["cells"]} == set(names)
    rng, key = random.Random(551), {}
    values, places = s["sides"][1]
    text = lambda p: b.piece(rows[p[0]], p[1])
    items = {"where": [], "does": []}
    for k, cell in enumerate(s["cells"]):
        label, sign = f"{cell[0]}/{cell[1]}", signs[cell]
        mid, peak = c54.scale(s["sides"][0][0][:, k] * sign)
        x = values[:, k] * sign
        on = [places[i] for i in c54.strong(x, places, mid, peak, rng, 60)]
        if len(on) >= ON:
            low = x.argsort().tolist()[: len(x) // 2]
            both = [(p, 1) for p in on[:ON]] + [(places[i], 0) for i in rng.sample(low, ON)]
            rng.shuffle(both)
            items["where"].append((label, [t for _, t in both], [f"{i + 1}. {text(p)}" for i, (p, _) in enumerate(both)]))
        lines, truth = [], []
        for r, j in on:
            if len(truth) == ON:
                break
            ids = rows[r][: j + 1]
            own = c54.effect(ids, [cell], usual)[0]
            if own[2] < LEAST:
                continue
            other = c54.effect(ids, [(cell[0], c54.similar(b.cells_at_last(ids)[0], usual, *cell, signs))], usual)[0]
            first = rng.random() < 0.5
            truth.append("A" if first else "B")
            one, two = (own, other) if first else (other, own)
            lines.append(f"{len(truth)}. {text((r, j))}\n   A: {c54.told(one)}\n   B: {c54.told(two)}")
        rest()
        if len(truth) == ON:
            items["does"].append((label, truth, lines))
        print(f"{label}: {len(on)} strong pieces, {len(truth)} where it matters")
    for part, some in items.items():
        wrong, right_book = swap_in_halves(len(some), rng)
        books, key[part] = ([], []), []
        for item, k in enumerate(rng.sample(range(len(some)), len(some))):
            label, truth, lines = some[k]
            key[part].append({"cell": label, "truth": truth, "right with": right_book[k]})
            for book in (0, 1):
                name = names[label if right_book[k] == book else some[wrong[k]][0]][part]
                books[book].append(f"\n## Item {item}\nDescription: {name}\n" + "\n".join(lines))
        for book in (0, 1):
            (SAVES / f"quiz55_{part}_{book}.txt").write_text("\n".join(books[book]), encoding="utf-8")
        print(f"{part}: {len(some)} of {MANY} cells can be tested")
    (SAVES / "quiz55_key.json").write_text(json.dumps(key), encoding="utf-8")


def judge():
    s, key, names = torch.load(PLACE), json.loads((SAVES / "quiz55_key.json").read_text()), json.loads(NAMES.read_text(encoding="utf-8"))
    table, result = {}, {}
    for part, size in (("where", 2 * ON), ("does", ON)):
        said = []
        for book in (0, 1):
            a = json.loads((SAVES / f"quiz55_answers_{part}_{book}.json").read_text())
            a = [a[str(i)] for i in range(len(key[part]))]
            said.append([[int(i + 1 in x) for i in range(size)] for x in a] if part == "where" else a)
        score = c54.marks(key[part], said)
        for v, m in zip(key[part], score):
            table.setdefault(v["cell"], {})[part] = m
        x = torch.tensor(score, dtype=torch.double) / size
        gap = (x[:, 0] - x[:, 1])[torch.randint(len(x), (2000, len(x)), generator=torch.Generator().manual_seed(0))].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
        right, wrong = x.mean(0).tolist()
        result[part] = right >= 0.75 and right - wrong >= 0.15 and gap[0] > 0
        print(f"{part.upper()} ({len(x)} cells): right names {right:.1%}, wrong names {wrong:.1%} (margin of the difference {gap[0]:+.1%} to {gap[1]:+.1%})")
    good = lambda m, bar: m is not None and m[0] >= bar and m[0] > m[1]
    held = {part: [c for c in s["cells"] if good(table.get(f"{c[0]}/{c[1]}", {}).get(part), bar)] for part, bar in (("where", 13), ("does", 7))}
    both = [c for c in held["where"] if c in held["does"]]
    for c in s["cells"]:
        label = f"{c[0]}/{c[1]}"
        t = table.get(label, {})
        print(f"{'BOTH' if c in both else 'where' if c in held['where'] else 'does' if c in held['does'] else '-':5} {label:8} effect {s['effects'][c]:+.2f} where {t.get('where')} does {t.get('does')} | {names[label]['where'][:75]} | {names[label]['does'][:75]}")
    rng = random.Random(7)
    sets = [both, held["does"], held["where"], s["cells"]] + [equally_active(s["got"], s["usual"], both, rng) for _ in range(20)]
    share, out, none, real = shares(s["ids"], s["got"], s["usual"], s["answer"], sets)
    top = lambda x: ", ".join(f"{b.spell(i)!r} {x[i].exp():.0%}" for i in x.topk(5).indices.tolist())
    print(f"\nreal: {top(real)}\nall cells average: {top(none)}")
    for name, some, x, o in zip(("both names hold", "does holds", "where holds", "all 30"), sets, share, out):
        print(f"{name} ({len(some)} cells): {x:.0%} of the score back; {top(o)}")
    print(f"as many equally active cells as 'both': {sum(share[4:]) / 20:.0%}")
    off = b.with_cells(s["ids"], [{c: s["usual"][c] for c in some} for some in (both, s["cells"])])
    print(f"the other way round, only these switched off: both names hold: {top(off[0])} | all 30: {top(off[1])}")
    ok = [s["share"] >= 0.5 and s["share"] >= 3 * s["other"], result["does"], share[0] >= 0.25]
    print("-> " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok, 1)))


if __name__ == "__main__":
    {"curve": curve, "sheets": sheets, "quiz": quiz, "judge": judge}[sys.argv[1]]()
