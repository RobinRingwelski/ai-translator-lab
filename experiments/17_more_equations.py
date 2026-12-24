"""Does a clean change of ONE fact exist if the equations also say what must stay?

In 16 one thinker at the last word added everything that separates two countries.
The capital changed in some wordings, but the language broke. The equations never
said it must stay. Now they can also contain:
  more wordings   other ways to ask for the capital: must change too
  other topics    language, currency, ... of the same country: must stay
For 14 other countries everything must stay, in every sentence that is used.

Judged only on what the equations have NOT seen. In every round one capital
wording and one WHOLE topic are left out, in turn.
Rules, fixed before running. A clean change needs all three, for one thinker:
  capital, left-out wording:   >= 50% the other country's
  topic that was left out:     >= 80% own answer
  countries left out:          >= 90% own capital
The wordings were picked before any change was made: only ones where the
untouched model gives a real answer. (Asked "Question: What is the capital of
Germany? Answer:" it says "Germany", so that wording from 15 is not used.)

Run from the project folder:
    .venv/Scripts/python.exe experiments/17_more_equations.py
"""

import importlib
import random

import torch

from lab import device, read, tokenizer
from rewrite import changed_weights, read_switches, smallest_change

e = importlib.import_module("15_change_a_fact")
CAPITAL = ["The capital city of {} is called", "The government of {} sits in its capital,", "The capital of {} is the city of",
           "Q: Name the capital city of {}. A:", "The parliament of {} meets in the capital,", "The embassy in {} is located in the capital,"]
TOPICS = {
    "language": ["The main language of {} is called", "Most people in {} speak", "The official language of {} is"],
    "currency": ["The currency of {} is the", "The money used in {} is called the"],
    "continent": ["We know that {} is a country on the continent of", "On the map, {} lies on the continent of"],
    "religion": ["The main religion in {} is", "The most common religion in {} is"],
}
KINDS = {  # which equations are used: (more capital wordings, other topics)
    "as in 16": (False, False), "+ more wordings": (True, False), "+ other topics": (False, True), "+ both": (True, True)}
THINKERS, PAIRS, KEEP = [21, 22], 48, 14

ALL = CAPITAL + sum(TOPICS.values(), [])
ids = {t: e.sentences(t) for t in ALL}
answer, after, switches = {}, {}, {}
for t in ALL:
    held, chance = read(ids[t])
    answer[t] = chance.argmax(-1)
    after[t] = {n: held[:, n + 1, -1].clone() for n in THINKERS}
    switches[t] = read_switches(ids[t], THINKERS, -1)
word = lambda a: tokenizer.decode(a).strip().lower()
real = {t: [any(c.isalpha() for c in word(a)) and word(a) not in ("the", "a", "in") for a in answer[t]] for t in ALL}
differ = lambda t, a, b: real[t][a] and real[t][b] and answer[t][a] != answer[t][b]
usable = [i for i in range(len(e.words)) if all(real[t][i] for t in CAPITAL)]


def solve(n, a, b, keep, change, stay):
    """Country a gets b's difference in the change sentences; all the rest adds what it did."""
    known, want = [], []
    for t in change + stay:
        rows = torch.tensor([a, *keep], device=device)
        w = torch.zeros(len(rows), after[t][n].shape[-1], device=device)
        if t in change:
            w[0] = after[t][n][b] - after[t][n][a]
        known.append(switches[t][n][rows])
        want.append(w)
    return {n: smallest_change(torch.cat(known), torch.cat(want))}


def main():
    random.seed(2), torch.manual_seed(2)
    options = [(a, b) for a in usable for b in usable if all(differ(t, a, b) for t in CAPITAL)]
    pairs = random.sample(options, PAIRS)
    print(f"{len(usable)} countries, {PAIRS} pairs. Judged on left-out questions only.\n")
    print(f"{'':32}{'capital, left-out wording':^28}{'left-out topic':^28}{'left-out':>10}")
    print(f"{'':32}{'other':>14}{'own':>10}{'':4}{'other':>14}{'own':>10}{'countries':>14}")
    ordinary = torch.cat([e.says(i) for i in e.rest])
    for n in THINKERS:
        by_topic, sizes, text = {}, {}, []
        for kind in [*KINDS, "random, same size as both"]:
            more, others = KINDS.get(kind, (True, True))
            capital, topic, free = [], [], []
            for i, (a, b) in enumerate(pairs):
                r = random.Random(i)  # the same countries and left-out questions for every kind
                keep = r.sample([x for x in usable if x not in (a, b)], KEEP)
                out_wording, out_topic = CAPITAL[i % len(CAPITAL)], list(TOPICS)[i // len(CAPITAL) % len(TOPICS)]
                change = [t for t in CAPITAL if t != out_wording]
                if not more:
                    change = [r.choice(change)]
                stay = [t for k, ts in TOPICS.items() if k != out_topic for t in ts] if others else []
                changes = solve(n, a, b, keep, change, stay)
                sizes.setdefault(kind, []).append((changes[n].norm() / e.layers[n].mlp.down_proj.weight.norm()).item())
                if kind not in KINDS:
                    changes = e.random_like(changes)
                with changed_weights(changes):
                    said = e.says(ids[out_wording])
                    capital.append((said[a] == answer[out_wording][b], said[a] == answer[out_wording][a]))
                    left = [x for x in usable if x not in (a, b, *keep)]
                    free.append((said[left] == answer[out_wording][left]).float().mean().item())
                    for t in TOPICS[out_topic]:
                        if differ(t, a, b):
                            now = e.says(ids[t][[a]])[0]
                            topic.append((now == answer[t][b], now == answer[t][a]))
                            if kind in KINDS:
                                by_topic.setdefault((kind, out_topic), []).append((now == answer[t][a]).item())
                    if kind == "+ both" and i % 6 == 0:
                        text.append((torch.cat([e.says(x) for x in e.rest]) == ordinary).float().mean().item())
            rate = lambda rows, k: sum(x[k].item() for x in rows) / len(rows)
            c, o, f = rate(capital, 0), rate(topic, 1), sum(free) / len(free)
            verdict = "  <- clean" if c >= 0.5 and o >= 0.8 and f >= 0.9 else ""
            print(f"thinker {n}  {kind:20.20}{c:14.0%}{rate(capital, 1):10.0%}{'':4}{rate(topic, 0):14.0%}{o:10.0%}{f:14.0%}{verdict}")
        print("    own answer kept, per left-out topic:")
        for kind in KINDS:
            print(f"      {kind:18}" + "".join(f"{k} {sum(v) / len(v):4.0%} ({len(v)})   " for k in TOPICS if (v := by_topic[kind, k])))
        print("    weights changed by: " + ", ".join(f"{k} {sum(v) / len(v):.1%}" for k, v in sizes.items() if k in KINDS))
        print(f"    ordinary sentences, same next word (+ both): {sum(text) / len(text):.0%}\n")


if __name__ == "__main__":
    main()
