"""Did 19 separate capital and city by meaning, or by how the sentence ends?

Written after seeing 19. There the capital still changed and other cities stayed.
But capital questions ending in "the city of" mostly stopped changing. Nearly all
city sentences in the equations end like that too. So maybe the equations only
learned "leave sentences with this ending alone".

Now everything that is judged first ends in "the city of", for capital and city
alike. Three ways to choose the capital sentences that must change:
  other ending   one that does not end in "the city of" (mostly the case in 19)
  same ending    "The capital of {} is the city of"
  both           one of each. This one decides.
Rule, fixed before running, for "both", on sentences ending in "the city of":
  capital >= 50% the other country's AND other cities >= 80% own -> by meaning.
  Otherwise -> the result of 19 depends on the ending.
New pairs. The sentences judged were not in any equation, but were seen in 19.

Run from the project folder:
    .venv/Scripts/python.exe experiments/20_meaning_or_ending.py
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
SAME = "The capital of {} is the city of"
TESTS = {
    "capital, same ending": ["The museum is in the capital of {}, the city of", "The parliament of {} is in the city of",
                             "The government of {} has its seat in the city of", "The president of {} lives in the city of"],
    "cities, same ending": ["In the south of {} lies the city of", "The farm is in the south of {}, near the city of", "The factory is in the west of {}, near the city of"],
    "capital, other ending": ["The president of {} lives in the capital,", "Tourists in {} often visit the capital,"],
    "cities, other ending": ["Q: Name a city by the sea in {}. A:", "Q: Name a port city in {}. A:"],
}
N, PAIRS = 22, 45
word = lambda a: tokenizer.decode(a).strip()
real = lambda a: any(c.isalpha() for c in word(a)) and word(a).lower() not in ("and", "which", "one", "the", "a", "an", "in", "called", "located", "known", "not", "also")

for t in CITIES:
    m.ids[t] = e.sentences(t)
    m.after[t] = {N: read(m.ids[t])[0][:, N + 1, -1].clone()}
    m.switches[t] = read_switches(m.ids[t], [N], -1)
asked = {t: e.sentences(t) for ts in TESTS.values() for t in ts}
own = {t: e.says(i) for t, i in asked.items()}
capitals = [{m.answer[t][i].item() for t in m.CAPITAL} for i in range(len(e.words))]
random.seed(5)
pairs = random.sample([(a, b) for a in m.usable for b in m.usable if all(m.differ(t, a, b) for t in m.CAPITAL)], PAIRS)
stay = sum(m.TOPICS.values(), []) + CITIES
others = [t for t in m.CAPITAL if t != SAME]
print(f"{'':26}{'':4}" + "".join(f"{n:^26}" for n in TESTS) + f"\n{'must change':30}" + f"{'other':>12}{'own':>6}{'':8}" * 4)
for kind in ("other ending", "same ending", "both"):
    rows = {n: [] for n in TESTS}
    for i, (a, b) in enumerate(pairs):
        r = random.Random(3000 + i)
        keep, one = r.sample([x for x in m.usable if x not in (a, b)], m.KEEP), r.choice(others)
        change = {"other ending": [one], "same ending": [SAME], "both": [SAME, one]}[kind]
        with changed_weights(m.solve(N, a, b, keep, change, stay)):
            for n, ts in TESTS.items():
                for t in ts:
                    x, y = own[t][a].item(), own[t][b].item()
                    fits = x not in capitals[a] if "cities" in n else x in capitals[a] and y in capitals[b]
                    if fits and x != y and real(own[t][a]) and real(own[t][b]):
                        now = e.says(asked[t][[a]])[0].item()
                        rows[n].append((now == y, now == x))
    share = {n: [sum(x[k] for x in v) / len(v) for k in (0, 1)] for n, v in rows.items()}
    print(f"{kind:30}" + "".join(f"{o:12.0%}{w:6.0%}{'':8}" for o, w in share.values()))
    if kind == "both":
        print("cases: " + ", ".join(f"{n} {len(v)}" for n, v in rows.items()))
        ok = share["capital, same ending"][0] >= 0.5 and share["cities, same ending"][1] >= 0.8
        print("-> " + ("by MEANING" if ok else "the result of 19 depends on the ENDING"))
