"""Is "content relies on thinkers 19 to 22" caused by the average we use?

In 25, removing a thinker meant: give it its average over all sentences. More
than half of those answers are grammar words and signs. So the average leans
towards them, and they would lose little by construction.

Written after seeing 25, rule fixed before running: with the same pairs, content
must lose >= 10 points more than grammar and signs in BOTH fair versions:
  fair average   half content, half grammar and signs
  nothing        the thinker adds zero
Also shown: the average of content only, which favours content. If the average
were the whole story, the difference would turn around there.
A sentence never helps to make its own average: averages come from set 3.

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/26_fair_average.py
"""

import importlib

import torch

from blank import kind_of_answer
from lab import device, read, tokenizer
from parts import read_parts, swap_parts

m = importlib.import_module("24_let_numbers_group")
s = torch.load(m.SAVED, weights_only=False)
EACH, LATE = m.EACH, [19, 20, 21, 22]
kinds = [kind_of_answer(tokenizer.decode(i), tokenizer.decode(a)) for i, a in zip(s["ids"].tolist(), s["answer"].tolist())]
is_content = lambda i: kinds[i] in ("name", "other word", "rest of a word", "repeat")
is_other = lambda i: kinds[i] in ("grammar", "other sign")
sure = s["chance"].exp()

pairs = []
for rows in (range(EACH), range(EACH, 2 * EACH)):  # the same pairs as in 25
    other = [i for i in rows if is_other(i)]
    for i in filter(is_content, rows):
        j = min(other, key=lambda j: abs(sure[i] - sure[j]), default=None)
        if j is not None and abs(sure[i] - sure[j]) <= 0.05:
            pairs.append((i, j))
            other.remove(j)


def average(rows):
    ids = s["ids"][rows].to(device)
    return sum(read_parts(ids[at : at + 32])[1].sum(0) for at in range(0, len(ids), 32)) / len(ids)


of_content, of_other = (average([i for i in range(2 * EACH, 3 * EACH) if f(i)]) for f in (is_content, is_other))
versions = {"average of grammar and signs": of_other, "fair average": (of_content + of_other) / 2, "average of content": of_content, "nothing": torch.zeros_like(of_other)}

lost = {v: [] for v in versions}
rows = [i for p in pairs for i in p]
for at in range(0, len(rows), 32):
    ids = s["ids"][rows[at : at + 32]].to(device)
    held, chance = read(ids)
    best = chance.max(-1)
    for v, usual in versions.items():
        usual = usual.expand(len(ids), -1, -1)
        lost[v].append(torch.stack([(1 - (swap_parts(held, None, usual, [], [n]).gather(1, best.indices[:, None])[:, 0] - best.values).exp()).clamp(-1, 1) for n in LATE], 1).cpu())
print(f"{len(pairs)} pairs. Average share of the chance lost, thinkers {LATE}")
print(f"{'replaced by':32}{'content':>9}{'grammar, signs':>16}{'difference':>12}   per thinker")
holds = {}
for v in versions:
    x = torch.cat(lost[v]).view(len(pairs), 2, len(LATE))
    a, b = x[:, 0].mean().item(), x[:, 1].mean().item()
    holds[v] = a - b >= 0.1
    print(f"{v:32}{a:9.0%}{b:16.0%}{100 * (a - b):9.0f} pts   " + ", ".join(f"{n}: {100 * d:+.0f}" for n, d in zip(LATE, (x[:, 0] - x[:, 1]).mean(0).tolist())))
print("-> " + ("HOLDS" if holds["fair average"] and holds["nothing"] else "does NOT hold: the average made it look so"))
