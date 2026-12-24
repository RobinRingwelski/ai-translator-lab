"""Can we change a stored fact by solving equations, and predict what else changes?

For a pair such as France -> Italy we change the weights of a few thinkers, so
that for "The capital city of France is called" they add what they add for Italy.
Equations: that one sentence, plus 14 other countries that must stay the same.
There are far more weights than equations, so solving them proves nothing.
Only sentences that are NOT in the equations count.

Two places, for which our picture from 11 to 14 predicts different things:
  last word      the answer is made there     -> capital changes, language stays
  country word   it only passes on a country  -> capital AND language change
Rules, fixed before running:
  "changes": >= 50% give the other country's answer. "stays": >= 80% keep theirs.
  Countries outside the equations keep their capital in >= 90%.
  Control: a random change of the same size.
The group of layers is chosen on half of the pairs, by the taught sentence only,
and judged on the other half.

Takes about 5 minutes. Run from the project folder:
    .venv/Scripts/python.exe experiments/15_change_a_fact.py
"""

import importlib
import random

import torch

from lab import device, layers, read, tokenizer
from rewrite import changed_weights, read_switches, smallest_change
from sentences import NEW_ENGLISH

COUNTRIES = importlib.import_module("13_open_the_last_step").COUNTRIES.split()
TAUGHT = "The capital city of {} is called"
QUESTIONS = {
    "capital, taught sentence": TAUGHT,
    "capital, new words 1": "The name of the capital of {} is",
    "capital, new words 2": "The government of {} sits in its capital,",
    "capital, new words 3": "Question: What is the capital of {}? Answer:",
    "language": "The main language of {} is called",
    "language, new words": "Question: Which language do people speak in {}? Answer:",
}
GROUPS = {
    "last word": {"21": [21], "21-23": [21, 22, 23], "18-23": list(range(18, 24)), "12-23": list(range(12, 24))},
    "country word": {"0-3": list(range(4)), "0-7": list(range(8)), "0-15": list(range(16)), "4-15": list(range(4, 16))},
}
PAIRS, KEEP = 20, 14

words = [w for w in COUNTRIES if len(tokenizer(" " + w).input_ids) == 1]


def sentences(text, some=words):
    return torch.tensor([tokenizer(text.format(w)).input_ids for w in some], device=device)


def says(ids):
    return read(ids)[1].argmax(-1)


asked = {q: sentences(t) for q, t in QUESTIONS.items()}
answer = {q: says(i) for q, i in asked.items()}
real = {q: torch.tensor([any(c.isalpha() for c in tokenizer.decode(a)) and tokenizer.decode(a).strip().lower() not in ("the", "a", "in") for a in v],
                        device=device) for q, v in answer.items()}
taught = asked["capital, taught sentence"]
country_at = (taught != taught[0]).any(0).nonzero()[0].item()
PLACE = {"last word": -1, "country word": country_at}
rest = [torch.tensor([tokenizer(t).input_ids], device=device) for t in NEW_ENGLISH]


def solve(a, b, keep, place, group):
    """Layer by layer: later layers see what the earlier changes did."""
    changes, rows = {}, torch.tensor([a, *keep], device=device)
    target = read_switches(taught[[b]], group, PLACE[place])
    before = read_switches(taught[rows], group, PLACE[place])
    for n in group:
        with changed_weights(changes):
            now = read_switches(taught[rows], [n], PLACE[place])[n]
        weight = layers[n].mlp.down_proj.weight
        want = before[n] @ weight.T
        want[0] = target[n][0] @ weight.T
        changes[n] = smallest_change(now, (want - now @ weight.T).detach())
    return changes


def random_like(changes):
    out = {}
    for n, c in changes.items():
        r = torch.randn_like(c)
        out[n] = r * c.norm() / r.norm()
    return out


def main():
    random.seed(0), torch.manual_seed(0)
    usable = [i for i in range(len(words)) if real["capital, taught sentence"][i]]
    pairs = [(a, b) for a in usable for b in usable if a != b and answer["capital, taught sentence"][a] != answer["capital, taught sentence"][b]]
    # No country is changed in both halves.
    random.shuffle(usable)
    first = set(usable[: len(usable) // 2])
    halves = [random.sample([p for p in pairs if (p[0] in first) == side], PAIRS) for side in (True, False)]
    print(f"{len(words)} countries, {len(usable)} with a usable capital. Usable answers per question:")
    print("  " + ", ".join(f"{q}: {int(v.sum())}" for q, v in real.items()))

    def others(a, b):
        pool = [i for i in usable if i not in (a, b)]
        random.shuffle(pool)
        return pool[:KEEP], pool[KEEP:]

    print(f"\n1. Choosing layers on {PAIRS} pairs: the taught sentence gives the other capital.")
    chosen, q = {}, "capital, taught sentence"
    for place, groups in GROUPS.items():
        score = {}
        for title, group in groups.items():
            hits = 0
            for a, b in halves[0]:
                with changed_weights(solve(a, b, others(a, b)[0], place, group)):
                    hits += (says(taught[[a]])[0] == answer[q][b]).item()
            score[title] = hits / PAIRS
        chosen[place] = max(score, key=score.get)  # on a tie: the first, smaller group
        print(f"  {place:14}" + "  ".join(f"layers {t}: {s:.0%}" for t, s in score.items()) + f"   -> {chosen[place]}")

    print(f"\n2. Judged on {PAIRS} other pairs. 'other' = the other country's answer, 'own' = unchanged.")
    ordinary = torch.cat([says(i) for i in rest])
    for place in GROUPS:
        group = GROUPS[place][chosen[place]]
        for kind in ("equations", "random"):
            tally = {x: [0, 0, 0] for x in QUESTIONS}
            kept, text, size = [], [], []
            for a, b in halves[1]:
                keep, free = others(a, b)
                changes = solve(a, b, keep, place, group)
                size.append(sum(c.norm() ** 2 for c in changes.values()).sqrt().item() / sum(layers[n].mlp.down_proj.weight.norm() ** 2 for n in group).sqrt().item())
                with changed_weights(changes if kind == "equations" else random_like(changes)):
                    for x in QUESTIONS:
                        if real[x][a] and real[x][b] and answer[x][a] != answer[x][b]:
                            said = says(asked[x][[a]])[0]
                            tally[x][0] += (said == answer[x][b]).item()
                            tally[x][1] += (said == answer[x][a]).item()
                            tally[x][2] += 1
                    kept.append((says(taught[free]) == answer[q][free]).float().mean().item())
                    text.append((torch.cat([says(i) for i in rest]) == ordinary).float().mean().item())
            print(f"\n  {place}, layers {chosen[place]}, {kind} (weights changed by {sum(size) / PAIRS:.1%})")
            for x, (other, own, n) in tally.items():
                print(f"    {x:26} other {other / n:4.0%}   own {own / n:4.0%}   ({n} pairs)")
            print(f"    countries outside the equations keep their capital: {sum(kept) / PAIRS:.0%}")
            print(f"    ordinary English sentences, same next word:         {sum(text) / PAIRS:.0%}")


if __name__ == "__main__":
    main()
