"""Two doubts about 15.

Written after seeing 15, with rules fixed before running this:
  1. The change at the country word worked everywhere. Did we change a fact, or
     does the model now simply READ "France" as "Italy"? Ask it to repeat the
     word. If it says the other country in >= 50%, it is a new name, not a fact.
     Also asked backwards ("Paris is the capital city of"), where "France" is
     not in the text: a changed fact should show there too.
  2. The change at the last word failed, but the test may have been unfair: the
     lookers still bring the old country. Now ONE thinker must add the whole
     difference between the two countries. The taught sentence then works by
     construction; only the other questions count, with the rules of 15:
     capital in new words >= 50% other, language >= 80% own.

Run from the project folder:
    .venv/Scripts/python.exe experiments/16_fact_or_new_name.py
"""

import importlib
import random

import torch

from lab import device, layers, read, tokenizer
from rewrite import changed_weights, read_switches, smallest_change

e = importlib.import_module("15_change_a_fact")
Q = "capital, taught sentence"
REPEAT = {"repeat 1": "dog dog, house house, green green, {}", "repeat 2": "Word: table. Again: table. Word: {}. Again:"}
LAST = [18, 20, 21, 22]


def solve_last(a, b, keep, n):
    """Thinker n must add everything that separates country b from country a after its layer."""
    rows = torch.tensor([a, *keep], device=device)
    held = read(e.taught[[a, b]])[0][:, n + 1, -1]
    want = torch.zeros(len(rows), held.shape[-1], device=device)
    want[0] = held[1] - held[0]
    return {n: smallest_change(read_switches(e.taught[rows], [n], -1)[n], want)}


def tally(jobs, asked, answer, real):
    """jobs: (a, b, changes). Share that gives the other answer, and its own, per question."""
    out = {q: [0, 0, 0] for q in asked}
    for a, b, changes in jobs:
        with changed_weights(changes):
            for q in asked:
                if real[q][a] and real[q][b] and answer[q][a] != answer[q][b]:
                    said = e.says(asked[q][[a]])[0]
                    out[q][0] += (said == answer[q][b]).item()
                    out[q][1] += (said == answer[q][a]).item()
                    out[q][2] += 1
    for q, (other, own, n) in out.items():
        print(f"    {q:26} other {other / max(n, 1):4.0%}   own {own / max(n, 1):4.0%}   ({n} pairs)")


random.seed(1), torch.manual_seed(1)
usable = [i for i in range(len(e.words)) if e.real[Q][i]]
pairs = random.sample([(a, b) for a in usable for b in usable if a != b and e.answer[Q][a] != e.answer[Q][b]], 20)
keeps = [random.sample([i for i in usable if i not in p], e.KEEP) for p in pairs]

print("1. A new fact or a new name? Change at the country word, layers 0-3.")
asked = {q: e.sentences(t) for q, t in REPEAT.items()}
answer = {q: e.says(i) for q, i in asked.items()}
name = torch.tensor([tokenizer(" " + w).input_ids[0] for w in e.words], device=device)
real = {q: v == name for q, v in answer.items()}  # only where it repeats correctly to begin with
print("    repeats the word when untouched: " + ", ".join(f"{q} {v.float().mean():.0%}" for q, v in real.items()))
jobs = [(a, b, e.solve(a, b, k, "country word", range(4))) for (a, b), k in zip(pairs, keeps)]
tally(jobs, asked, answer, real)
backwards = [torch.tensor([tokenizer(tokenizer.decode(c).strip() + " is the capital city of").input_ids], device=device) for c in e.answer[Q]]
right = [(e.says(i)[0] == name[n]).item() for n, i in enumerate(backwards)]
result = []
for a, b, changes in jobs:
    if right[a]:
        with changed_weights(changes):
            said = e.says(backwards[a])[0]
        result.append((said == name[a]).item())
print(f"    backwards, still names its own country: {sum(result)}/{len(result)}")
del jobs

print("\n2. One thinker at the last word adds the whole difference.")
for n in LAST:
    jobs = [(a, b, solve_last(a, b, k, n)) for (a, b), k in zip(pairs, keeps)]
    size = sum((c[n].norm() / layers[n].mlp.down_proj.weight.norm()).item() for *_, c in jobs) / len(jobs)
    print(f"  thinker {n} (weights changed by {size:.1%})")
    tally(jobs, e.asked, e.answer, e.real)
    free = []
    for (a, b, changes), k in zip(jobs, keeps):
        out = [i for i in usable if i not in (a, b, *k)]
        with changed_weights(changes):
            free.append((e.says(e.taught[out]) == e.answer[Q][out]).float().mean().item())
    print(f"    countries outside the equations keep their capital: {sum(free) / len(free):.0%}")
