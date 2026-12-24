"""Does the one setting that passed in 17 pass again, with everything new?

17 tried 8 settings and one passed, not by much: thinker 22, one capital wording
that must change, other topics that must stay. That can be luck. So here is only
that setting, once, with pairs, capital wordings and topics that 17 never used.

Rules, fixed before running, the same bars as in 17:
  capital, new wordings: >= 50% the other country's
  new topics together:   >= 80% own answer
  countries left out:    >= 90% own capital
The first run could not judge the topics: the untouched model gave no real answer
to nearly all of those questions, so 6 cases were left. The topic and city
questions below were chosen on the untouched model only, before seeing what the
change does to them. The capital wordings are the same as in the first run.

Apart from that, with the same 80% bar: questions about OTHER cities, which lie
close to the capital. Do they stay? If not, the change is not only about the capital.
Only cases where the untouched model names a city that is not its answer for the capital.

Run from the project folder:
    .venv/Scripts/python.exe experiments/18_does_it_hold.py
"""

import importlib
import random

import torch

from lab import device, tokenizer
from rewrite import changed_weights

e, m = importlib.import_module("15_change_a_fact"), importlib.import_module("17_more_equations")
TESTS = {
    "capital": ["The name of the capital of {} is", "The president of {} lives in the capital,", "The museum is in the capital of {}, the city of",
                "Tourists in {} often visit the capital,"],
    "topics": ["Q: Name a country next to {}. A:", "Q: Name the most popular sport in {}. A:", "Q: Name the ocean or sea near {}. A:",
               "The climate in {} is", "The country {} is ruled by a", "Internet addresses in {} end with .", "The code for phone calls to {} is +"],
    "cities": ["Q: Name a port city in {}. A:", "Q: Name a city in the south of {}. A:", "Q: Name a city in {} that is not the capital. A:"],
}
N, PAIRS = 22, 60
word = lambda a: tokenizer.decode(a).strip()
real = lambda a: any(c.isalnum() for c in word(a)) and word(a).lower() not in ("and", "which", "one", "the", "a", "an", "in", "called", "located", "known", "not", "also")

random.seed(2)  # the pairs of 17, to leave them out
options = [(a, b) for a in m.usable for b in m.usable if all(m.differ(t, a, b) for t in m.CAPITAL)]
used = set(random.sample(options, m.PAIRS))
random.seed(3), torch.manual_seed(3)
pairs = random.sample([p for p in options if p not in used], PAIRS)
stay = sum(m.TOPICS.values(), [])
asked = {t: e.sentences(t) for ts in TESTS.values() for t in ts}
own = {t: e.says(i) for t, i in asked.items()}
capitals = [{m.answer[t][i].item() for t in m.CAPITAL} for i in range(len(e.words))]

for kind in ("equations", "random"):
    rows, free, examples = {t: [] for t in asked}, [], []
    for i, (a, b) in enumerate(pairs):
        r = random.Random(1000 + i)
        keep = r.sample([x for x in m.usable if x not in (a, b)], m.KEEP)
        left = [x for x in m.usable if x not in (a, b, *keep)]
        changes = m.solve(N, a, b, keep, [r.choice(m.CAPITAL)], stay)
        with changed_weights(changes if kind == "equations" else e.random_like(changes)):
            for t in asked:
                if real(own[t][a]) and real(own[t][b]) and own[t][a] != own[t][b] and not (t in TESTS["cities"] and own[t][a].item() in capitals[a]):
                    now = e.says(asked[t][[a]])[0]
                    rows[t].append(((now == own[t][b]).item(), (now == own[t][a]).item()))
                    if i < 25 and t in (TESTS["capital"][1], TESTS["cities"][0]):
                        examples.append(f"{t.format(e.words[a])} {word(own[t][a])} -> {word(now)}   (pair: {e.words[b]})")
            t = TESTS["capital"][1]
            left = [x for x in left if real(own[t][x])]
            free.append((e.says(asked[t][left]) == own[t][left]).float().mean().item())
    print(f"\n{kind}{'':44}{'other':>8}{'own':>6}")
    share = lambda some, k: sum(x[k] for x in some) / max(len(some), 1)
    for name, ts in TESTS.items():
        for t in ts:
            print(f"    {t:52.52}{share(rows[t], 0):6.0%}{share(rows[t], 1):6.0%}   ({len(rows[t])} pairs)")
        both = sum((rows[t] for t in ts), [])
        print(f"  {name + ' together':54}{share(both, 0):6.0%}{share(both, 1):6.0%}   ({len(both)})")
    print(f"  countries left out, own capital: {sum(free) / len(free):.0%}")
    if kind == "equations":
        c, o, f = share(sum((rows[t] for t in TESTS["capital"]), []), 0), share(sum((rows[t] for t in TESTS["topics"]), []), 1), sum(free) / len(free)
        print(f"  -> {'HOLDS' if c >= 0.5 and o >= 0.8 and f >= 0.9 else 'DOES NOT HOLD'}")
        print("  Some examples:\n    " + "\n    ".join(examples[:16]))
