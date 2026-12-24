"""Can the capital be changed while the other cities of the country stay?

In 18 we changed the capital of a country, and its other cities changed too.
Either the change was too rough, or the model keeps them together. Now the
equations also say: asked for another city of the country, add what you did.

Same setting as 18 (thinker 22, one capital wording must change, four topics
must stay, 14 other countries must stay), with and without six city wordings
that must stay. Judged on wordings the equations have not seen.

Rules, fixed before running. Capital and city can be separated here if all hold:
  capital, new wordings:  >= 50% the other country's
  other cities:           >= 80% own answer
  topics:                 >= 80% own answer
  countries left out:     >= 90% own capital
Otherwise: not separated at this place in this way, which does not prove that
the model cannot keep them apart.
Extra, without a bar: capital questions that do not use the word "capital".

City questions count only where the untouched model names a real city that is not
its answer for the capital. We read the untouched answers before choosing them.

Run from the project folder:
    .venv/Scripts/python.exe experiments/19_capital_or_city.py
"""

import importlib
import random

import torch

from lab import device, read, tokenizer
from rewrite import changed_weights, read_switches

e, m = importlib.import_module("15_change_a_fact"), importlib.import_module("17_more_equations")
CITIES = ["A well-known port in {} is the city of", "In the north of {} lies the city of", "On the coast of {} lies the city of",
          "In the mountains of {} lies the town of", "They spent their holiday on the coast of {}, in the town of",
          "The factory is in the north of {}, near the city of"]
TESTS = {
    "capital": ["The president of {} lives in the capital,", "The museum is in the capital of {}, the city of", "Tourists in {} often visit the capital,"],
    "cities": ["In the south of {} lies the city of", "The ship arrived in {}, in the port of", "The farm is in the south of {}, near the city of",
               "Q: Name a city by the sea in {}. A:", "Q: Name a port city in {}. A:"],
    "topics": ["Q: Name a country next to {}. A:", "Q: Name the most popular sport in {}. A:", "The climate in {} is",
               "The country {} is ruled by a", "Internet addresses in {} end with ."],
    "no word 'capital'": ["The parliament of {} is in the city of", "The government of {} has its seat in the city of", "The president of {} lives in the city of"],
}
N, PAIRS = 22, 60
word = lambda a: tokenizer.decode(a).strip()
real = lambda a: any(c.isalnum() for c in word(a)) and word(a).lower() not in ("and", "which", "one", "the", "a", "an", "in", "called", "located", "known", "not", "also")

for t in CITIES:  # let solve() from 17 use these sentences too
    m.ids[t] = e.sentences(t)
    m.after[t] = {N: read(m.ids[t])[0][:, N + 1, -1].clone()}
    m.switches[t] = read_switches(m.ids[t], [N], -1)
asked = {t: e.sentences(t) for ts in TESTS.values() for t in ts}
own = {t: e.says(i) for t, i in asked.items()}
capitals = [{m.answer[t][i].item() for t in m.CAPITAL} for i in range(len(e.words))]


def counts(name, t, a, b):
    if not (real(own[t][a]) and real(own[t][b]) and own[t][a] != own[t][b]):
        return False
    is_capital = own[t][a].item() in capitals[a]
    return not is_capital if name == "cities" else is_capital and own[t][b].item() in capitals[b] if "capital" in name else True


random.seed(4), torch.manual_seed(4)
pairs = random.sample([(a, b) for a in m.usable for b in m.usable if all(m.differ(t, a, b) for t in m.CAPITAL)], PAIRS)
topics = sum(m.TOPICS.values(), [])
result, examples = {}, []
for kind, stay in [("without cities (as 18)", topics), ("cities must stay", topics + CITIES), ("random change", topics + CITIES)]:
    rows, free = {t: [] for t in asked}, []
    for i, (a, b) in enumerate(pairs):
        r = random.Random(2000 + i)
        keep = r.sample([x for x in m.usable if x not in (a, b)], m.KEEP)
        changes = m.solve(N, a, b, keep, [r.choice(m.CAPITAL)], stay)
        with changed_weights(e.random_like(changes) if kind == "random change" else changes):
            for name, ts in TESTS.items():
                for t in ts:
                    if counts(name, t, a, b):
                        now = e.says(asked[t][[a]])[0]
                        rows[t].append((now == own[t][b], now == own[t][a], now.item() in capitals[b]))
                        if kind == "cities must stay" and i < 12 and t in (TESTS["capital"][1], TESTS["cities"][1]):
                            examples.append(f"{t.format(e.words[a])}  {word(own[t][a])} -> {word(now)}   (pair: {e.words[b]})")
            t = TESTS["capital"][1]
            left = [x for x in m.usable if x not in (a, b, *keep) and real(own[t][x])]
            free.append((e.says(asked[t][left]) == own[t][left]).float().mean().item())
    result[kind] = rows, sum(free) / len(free)

share = lambda some, k: sum(float(x[k]) for x in some) / max(len(some), 1)
print(f"{'':54}" + "".join(f"{k:^30}" for k in result) + "\n" + f"{'':54}" + f"{'other':>8}{'own':>6}{'new capital':>13}   " * 3)
for name, ts in TESTS.items():
    for t in [*ts, None]:
        line = f"    {t:50.50}" if t else f"  {name + ' together':52}"
        for rows, _ in result.values():
            some = rows[t] if t else sum((rows[x] for x in ts), [])
            line += f"{share(some, 0):8.0%}{share(some, 1):6.0%}{share(some, 2):13.0%}   "
        print(line + f"({len(some)} cases)")
print(f"  {'countries left out, own capital':52}" + "".join(f"{f:14.0%}{'':16}" for _, f in result.values()))
for kind, (rows, f) in result.items():
    c, city, topic = (share(sum((rows[t] for t in TESTS[n]), []), k) for n, k in (("capital", 0), ("cities", 1), ("topics", 1)))
    print(f"  {kind}: {'SEPARATED' if c >= 0.5 and city >= 0.8 and topic >= 0.8 and f >= 0.9 else 'not separated'}")
print("\nSome examples with 'cities must stay':\n  " + "\n  ".join(examples))
