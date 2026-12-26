"""Can we give the small cells inside the thinkers a name that holds up?

A thinker has thousands of cells (4864 in Qwen). Each cell looks at the list of
numbers, gets one number itself (how strongly it is on), and adds its own fixed
pattern that many times. So a cell is a small rule: "if this, then add that".

  choose  10 questions in two wordings. Per question the 5 cells at the last word
          that help the answer most in wording 1: the best 60 by a quick estimate,
          then really set to their average, one at a time.
  sheets  per cell: the text pieces where it is strongest on (half of the articles)
          and the words it pushes up and down. Claude reads these and writes a name
          into data/cell_names.json. Nothing else is looked at.
  quiz    from the OTHER articles: 8 pieces where the cell is on (drawn from its
          strongest 1%) and 8 where it is not (drawn from its lowest half), mixed.
          Two blind judges see only names and pieces. Every cell gets its own name
          with one judge and the name of another cell with the other judge.
  judge   compares, and does the switch-off test.

"On" goes in the direction the cell had in the question: some work below zero.

Rules, fixed before the first run (Qwen only: a first page, no claim about AIs):
  1. The names hold: with the right name >= 75% of the pieces are judged right, and
     >= 15 points more than with a wrong name (95% margin above 0).
  2. Most cells have a name: >= half of them get >= 13 of 16 right with the right
     name, and more than with the wrong one.
  3. The cells matter beyond one wording: the 5 cells of wording 1, set to their
     average in wording 2, take away >= 25% of the chance of the answer on
     average, and >= 4 times as much as 5 cells from the same layers that are
     about as strongly on (average of 10 draws).
1 and 2 true: single cells can go into a dictionary. 1 true, 2 not: only some can.
1 not true: single cells are the wrong place, look for combinations.

Run from the project folder, in this order:
    .venv/Scripts/python.exe experiments/53_a_dictionary_of_cells.py choose|sheets|quiz|judge
"""

import importlib
import json
import random
import sys

import torch

from cool import rest
from lab import LEAD, STAGES, START, device, layers, model, tokenizer
from which_model import SAVES

QUESTIONS = [
    ("The cat sat on the", "Our old cat was sleeping on the"),
    ("The capital of France is", "Paris and London are capitals. The capital city of France is"),
    ("Monday, Tuesday, Wednesday,", "The days are Monday, then Tuesday, then Wednesday, then"),
    ("The opposite of hot is", "Hot is the opposite of"),
    ("She opened the door with her", "He unlocked the front door with his"),
    ("Two plus two equals", "If you add two and two, you get"),
    ("He was so tired that he fell", "She was exhausted and quickly fell"),
    ("The doctor told the patient to take the", "The nurse gave the patient the"),
    ("I would like a cup of", "Every morning she drinks a cup of"),
    ("The sun rises in the", "Every day the sun comes up in the"),
    ("Once upon a", "The story began: once upon a"),
    ("Thank you very", "I want to say thank you very"),
    ("In winter it is very", "The weather in January is very"),
    ("Romeo and", "Shakespeare wrote Romeo and"),
    ("The dog began to", "When the dog saw the stranger, it started to"),
    ("She plays the piano and he plays the", "One brother plays the piano, the other plays the"),
]
MANY, PER, FIRST, ON = 10, 5, 60, 8


def rows_of(texts):
    return [LEAD + tokenizer(t).input_ids for t in texts]


def cells_at_last(ids, slopes=False):
    """[layer, cell] at the last word, the log-chances, and how much the answer's log-chance changes per unit of every cell."""
    got, nudges, handles = {}, {}, []

    def hook(n):
        def f(_m, args):
            nudge = torch.zeros_like(args[0][:, -1], requires_grad=True)
            nudges[n], got[n] = nudge, args[0][0, -1].detach()
            return (torch.cat([args[0][:, :-1], (args[0][:, -1] + nudge)[:, None]], 1),)
        return f

    for n, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(n)))
    try:
        with torch.enable_grad():
            chance = model(torch.tensor([ids], device=device), use_cache=False).logits[0, -1].log_softmax(-1)
            grads = torch.autograd.grad(chance.max(), [nudges[n] for n in range(STAGES)]) if slopes else None
    finally:
        for h in handles:
            h.remove()
    return torch.stack([got[n] for n in range(STAGES)]), chance.detach(), torch.stack([g[0] for g in grads]) if slopes else None


@torch.no_grad()
def with_cells(ids, versions):
    """The log-chances at the last word for several versions. A version = {(layer, cell): value}."""
    by_layer, handles = {}, []
    for i, v in enumerate(versions):
        for (n, c), x in v.items():
            by_layer.setdefault(n, []).append((i, c, float(x)))

    def hook(changes):
        def f(_m, args):
            new = args[0].clone()
            for i, c, x in changes:
                new[i, -1, c] = x
            return (new,)
        return f

    for n, changes in by_layer.items():
        handles.append(layers[n].mlp.down_proj.register_forward_pre_hook(hook(changes)))
    try:
        return model(torch.tensor([ids] * len(versions), device=device), use_cache=False).logits[:, -1].log_softmax(-1)
    finally:
        for h in handles:
            h.remove()


def texts(many=1500):
    """Two sets of sentences from different articles: for naming, for the quiz."""
    everything = [(a, t) for a, t in importlib.import_module("08_ordinary_text").sentences() if "<unk>" not in t]
    random.Random(53).shuffle(everything)
    out = []
    for side in (0, 1):
        rows = [r[:48] for r in rows_of([t for a, t in everything if a % 2 == side][: 2 * many]) if len(r) >= 12][:many]
        out.append(sorted(rows, key=len))
    return out


@torch.no_grad()
def over_text(rows, cells=None):
    """cells=None: the average of every cell, [layer, cell]. Otherwise the chosen cells at every place: [place, cell], and the places."""
    total, count, found, places = 0, 0, [], []
    for at in range(0, len(rows), 16):
        some = rows[at : at + 16]
        longest = max(map(len, some))
        ids = torch.tensor([r + [START] * (longest - len(r)) for r in some], device=device)
        real = torch.tensor([[2 <= j < len(r) for j in range(longest)] for r in some], device=device)  # the first pieces are odd
        got, handles = {}, []
        for n, layer in enumerate(layers):
            pick = None if cells is None else [c for m, c in cells if m == n]
            if cells is None or pick:
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(
                    lambda _m, a, n=n, pick=pick: got.__setitem__(n, a[0][real].sum(0) if pick is None else a[0][real][:, pick])))
        try:
            model.model(ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        if cells is None:
            total, count = total + torch.stack([got[n] for n in range(STAGES)]), count + real.sum().item()
        else:
            order = [x for n in sorted(got) for x in cells if x[0] == n]
            values = torch.cat([got[n] for n in sorted(got)], 1)
            found.append(values[:, [order.index(x) for x in cells]].cpu())
            places += [(at + i, j) for i, j in real.nonzero().tolist()]
        rest()
    return total / count if cells is None else (torch.cat(found), places)


def spell(i):
    return tokenizer.decode(i).replace("\n", "\\n")


def piece(row, j, before=14):
    """The text up to and with this place; the last piece between [[ ]]."""
    return tokenizer.decode(row[max(0, j - before) : j]).replace("\n", " ") + "[[" + spell(row[j]) + "]]"


def choose():
    usual = over_text(texts()[0]).cpu()
    out = []
    for first, second in QUESTIONS:
        ids, again = rows_of((first, second))
        got, chance, slopes = cells_at_last(ids, slopes=True)
        answer = chance.argmax().item()
        _, chance2, _ = cells_at_last(again)
        word = spell(answer)
        good = chance2.argmax().item() == answer and word.strip().isalpha()
        print(f"{'use ' if good and len(out) < MANY else 'skip'} {first!r} -> {word!r} {chance.max().exp():.0%} | wording 2: {spell(chance2.argmax().item())!r} {chance2.max().exp():.0%}")
        if not good or len(out) == MANY:
            continue
        guess = ((got.cpu() - usual) * slopes.cpu()).flatten().topk(FIRST).indices.tolist()
        cells = [divmod(i, got.shape[1]) for i in guess]
        real = chance[answer] - with_cells(ids, [{c: usual[c]} for c in cells])[:, answer]
        best = real.topk(PER).indices.tolist()
        out.append({"question": first, "second": second, "answer": answer, "cells": [(*cells[i], real[i].item(), got[cells[i]].item()) for i in best]})
        print("      " + ", ".join(f"layer {n} cell {c}: {d:+.2f} (at {v:.1f}, usually {usual[n, c]:.1f})" for n, c, d, v in out[-1]["cells"]))
        rest()
    torch.save({"questions": out, "usual": usual}, SAVES / "cells.pt")


def chosen():
    """The different cells, each with the direction it had: +1 above its average, -1 below."""
    s, out = torch.load(SAVES / "cells.pt"), {}
    for q in s["questions"]:
        for n, c, _, v in q["cells"]:
            out.setdefault((n, c), 1 if v > s["usual"][n, c] else -1)
    return s, out


def sheets():
    s, signs = chosen()
    rows = texts()[0]
    values, places = over_text(rows, list(signs))
    table = model.lm_head.weight.detach()
    centred = table - table.mean(0)
    for k, ((n, c), sign) in enumerate(signs.items()):
        x = values[:, k] * sign
        seen, lines = set(), []
        for i in x.argsort(descending=True).tolist():
            r, j = places[i]
            if r not in seen:  # one per sentence
                seen.add(r)
                lines.append(f"   {x[i]:6.1f}  {piece(rows[r], j)}")
            if len(lines) == 14:
                break
        push = sign * (layers[n].mlp.down_proj.weight[:, c].detach() * model.model.norm.weight.detach()) @ centred.T
        words = lambda p: ", ".join(spell(i).strip() for i in p.topk(12).indices.tolist())
        used = [q["question"] + " -> " + spell(q["answer"]) for q in s["questions"] if (n, c) in [tuple(y[:2]) for y in q["cells"]]]
        print(f"\n=== {n}/{c}  direction {sign:+d}, average {x.mean():.1f}. Up: {words(push)}. Down: {words(-push)}")
        print("\n".join(lines))
        assert used


def quiz():
    s, signs = chosen()
    names = json.loads((SAVES / "cell_names.json").read_text(encoding="utf-8"))
    cells = list(signs)
    assert {f"{n}/{c}" for n, c in cells} == set(names)
    rows = texts()[1]
    values, places = over_text(rows, cells)
    rng = random.Random(53)
    order = rng.sample(range(len(cells)), len(cells))
    wrong = {a: b for a, b in zip(order, order[1:] + order[:1])}  # everyone gets another one's name, every name once
    first_right = set(rng.sample(range(len(cells)), len(cells) // 2))
    key, books = {}, ([], [])
    for k, (cell, sign) in enumerate(signs.items()):
        ranks = (values[:, k] * sign).argsort(descending=True).tolist()
        on = rng.sample(ranks[: len(ranks) // 100], ON)
        off = rng.sample(ranks[len(ranks) // 2 :], ON)
        items = [(i, 1) for i in on] + [(i, 0) for i in off]
        rng.shuffle(items)
        label = "{}/{}"
        key[k] = {"cell": label.format(*cell), "truth": [t for _, t in items], "right with": 0 if k in first_right else 1}
        for book in (0, 1):
            right = key[k]["right with"] == book
            name = names[label.format(*(cell if right else cells[wrong[k]]))]
            books[book].append(f"\n## Item {k}\nDescription: {name}\n" + "\n".join(f"{i + 1}. {piece(rows[places[p][0]], places[p][1])}" for i, (p, _) in enumerate(items)))
    for book in (0, 1):
        (SAVES / f"quiz_{book}.txt").write_text("\n".join(books[book]), encoding="utf-8")
    (SAVES / "quiz_key.json").write_text(json.dumps(key), encoding="utf-8")
    print(f"{len(cells)} cells, 2 books of {len(cells) * 2 * ON} pieces")


def judge():
    s, signs = chosen()
    key = json.loads((SAVES / "quiz_key.json").read_text())
    said = [json.loads((SAVES / f"quiz_answers_{b}.json").read_text()) for b in (0, 1)]
    names = json.loads((SAVES / "cell_names.json").read_text(encoding="utf-8"))
    score = []
    for k, v in key.items():
        marks = [sum((i + 1 in said[b][k]) == bool(t) for i, t in enumerate(v["truth"])) for b in (0, 1)]
        score.append((marks[v["right with"]], marks[1 - v["right with"]]))
        print(f"{v['cell']:9} right name {score[-1][0]:2}/16, wrong name {score[-1][1]:2}/16   {names[v['cell']]}")
    x = torch.tensor(score, dtype=torch.double) / (2 * ON)
    gap = (x[:, 0] - x[:, 1])[torch.randint(len(x), (2000, len(x)), generator=torch.Generator().manual_seed(0))].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    named = ((x[:, 0] >= 13 / 16) & (x[:, 0] > x[:, 1])).double().mean().item()
    print(f"\n1. Right names {x[:, 0].mean():.1%}, wrong names {x[:, 1].mean():.1%} (margin of the difference {gap[0]:+.1%} to {gap[1]:+.1%})\n2. Cells with a name that holds: {named:.0%} of {len(x)}")
    lost, lost_r, rng = [], [], random.Random(1)
    for q in s["questions"]:
        ids = rows_of((q["second"],))[0]
        got, chance, _ = cells_at_last(ids)
        own = [tuple(c[:2]) for c in q["cells"]]
        away = (got.cpu() - s["usual"]).abs()
        versions = [{c: s["usual"][c] for c in own}]
        for _ in range(10):
            v = {}
            for n, c in own:  # one of the 20 cells of the same layer that are about as far from their average
                near = [i for i in (away[n] - away[n, c]).abs().argsort().tolist()[:40] if (n, i) not in own and (n, i) not in v]
                pick = rng.choice(near[:20])
                v[n, pick] = s["usual"][n, pick]
            versions.append(v)
        after = with_cells(ids, versions)[:, q["answer"]].exp() / chance[q["answer"]].exp()
        lost.append(1 - after[0].item())
        lost_r.append(1 - after[1:].mean().item())
        print(f"   {q['second']!r} -> {spell(q['answer'])!r}: lost {lost[-1]:.0%}, other cells {lost_r[-1]:.0%}")
    a, b = sum(lost) / len(lost), sum(lost_r) / len(lost_r)
    print(f"3. Wording 2: {a:.0%} of the chance lost, other cells {b:.0%}")
    ok = [x[:, 0].mean() >= 0.75 and x[:, 0].mean() - x[:, 1].mean() >= 0.15 and gap[0] > 0, named >= 0.5, a >= 0.25 and a >= 4 * b]
    print("-> " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok, 1)))


if __name__ == "__main__":
    {"choose": choose, "sheets": sheets, "quiz": quiz, "judge": judge}[sys.argv[1]]()
