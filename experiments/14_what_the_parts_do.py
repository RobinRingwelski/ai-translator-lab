"""What do the three parts from 13 do, and which of them knows the question?

13 found that lookers 21.6 and 21.1 and thinker 21 mostly decide the capital.
It called what the lookers bring "raw material", but that test was unfair: all
other parts were frozen at A's values and kept voting for A's answer.

Written after seeing 13, with rules fixed before running this:
  1. Neutral freeze: everything else is held at the average over all countries.
     Lookers alone reach B's answer >= 50%   -> they bring a ready answer
     under 25%                               -> they bring raw material
     in between                              -> unclear
  2. Who knows the question? Same country, but one part comes from the LANGUAGE
     question. If "Paris" flips to "French" in >= 50%, that part carries the
     question. Also done the other way round.

Run from the project folder:
    .venv/Scripts/python.exe experiments/14_what_the_parts_do.py
"""

import importlib

import torch

from lab import STAGES, carry_on, device, model, swapped, tokenizer
from parts import looker_adds, swap_parts

step = importlib.import_module("13_open_the_last_step")
FIRST = step.FIRST
LOOKERS, THINKERS = [(21, 6), (21, 1)], [21]
ALL_LOOKERS = [p for p in step.SCANNED if p[1] != "thinker"]
ALL_THINKERS = list(range(FIRST, STAGES))

capital = step.Question("The capital city of {} is called", step.COUNTRIES)
language = step.Question("The main language of {} is called", step.COUNTRIES)
both = [w for w in capital.words if w in language.words]
c = torch.tensor([capital.words.index(w) for w in both], device=device)
l = torch.tensor([language.words.index(w) for w in both], device=device)
differ = capital.answer[c] != language.answer[l]
both, c, l = [w for w, d in zip(both, differ) if d], c[differ], l[differ]
print(f"{len(both)} countries with a usable answer to both questions.")

verdict = lambda x: "a ready answer" if x >= 0.5 else "raw material" if x < 0.25 else "unclear"
print("\n1. Neutral freeze: all other scanned parts at their average over countries.")
print(f"{'':12}{'nothing added':>15}{'lookers':>10}{'thinker 21':>12}{'all three':>11}{'everything':>12}")
for title, q in [("capital", capital), ("language", language)]:
    def reach(lookers, thinkers):
        looks, thoughts = (x.mean(0, keepdim=True).expand_as(x).clone() for x in (q.looks, q.thoughts))
        for n, h in lookers:
            looks[:, n, h] = q.looks[:, n, h]
        thoughts[:, thinkers] = q.thoughts[:, thinkers]
        return (swap_parts(q.held, looks, thoughts, ALL_LOOKERS, ALL_THINKERS).argmax(-1) == q.answer).float().mean().item()
    r = [reach([], []), reach(LOOKERS, []), reach([], THINKERS), reach(LOOKERS, THINKERS), reach(ALL_LOOKERS, ALL_THINKERS)]
    print(f"{title:12}{r[0]:15.0%}{r[1]:10.0%}{r[2]:12.0%}{r[3]:11.0%}{r[4]:12.0%}   lookers bring: {verdict(r[1])}")

print("\n2. Who knows the question? Same country, parts from the other question.")
print(f"{'':34}{'asked capital, says':^26}{'asked language, says':^26}")
print(f"{'swapped in':34}{'capital':>13}{'language':>13}{'capital':>13}{'language':>13}")


def ask(swap):
    out = []
    for q, i, other, j in [(capital, c, language, l), (language, l, capital, c)]:
        top = swap(q, i, other, j).argmax(-1)
        out += [(top == capital.answer[c]).float().mean().item(), (top == language.answer[l]).float().mean().item()]
    return out


def part_swap(lookers, thinkers):
    return lambda q, i, o, j: swap_parts(q.held[i], o.looks[j], o.thoughts[j], lookers, thinkers)


for title, swap in [
    ("nothing", part_swap([], [])),
    ("the two lookers", part_swap(LOOKERS, [])),
    ("thinker 21", part_swap([], THINKERS)),
    ("all three", part_swap(LOOKERS, THINKERS)),
    ("thinkers 21, 22, 23", part_swap([], [21, 22, 23])),
    ("the last word itself, stage 21", lambda q, i, o, j: swapped(q.held[i], 21, o.held[j][:, 21], [-1])),
    ("the last word itself, stage 16", lambda q, i, o, j: swapped(q.held[i], 16, o.held[j][:, 16], [-1])),
    ("the country word, stage 16", lambda q, i, o, j: swapped(q.held[i], 16, o.held[j][:, 16], [q.spot])),
]:
    print(f"{title:34}" + "".join(f"{x:13.0%}" for x in ask(swap)))

print("\nA hint, not proof: read directly as words, which does each part favour?")
print("Share of countries where the capital scores above the language. Knowing the question would give 100% and 0%.")
with torch.no_grad():
    def favours(add_c, add_l):
        out = []
        for add in (add_c, add_l):
            s = model.lm_head(add)
            s = s - s.mean(0)
            row = torch.arange(len(c), device=device)
            out.append((s[row, capital.answer[c]] > s[row, language.answer[l]]).float().mean().item())
        return f"asked capital {out[0]:4.0%}, asked language {out[1]:4.0%}"

    for n, h in LOOKERS:
        print(f"  looker {n}.{h}:  {favours(looker_adds(capital.looks, n, h)[c], looker_adds(language.looks, n, h)[l])}")
    for n in (21, 22, 23):
        print(f"  thinker {n}:   {favours(capital.thoughts[c, n], language.thoughts[l, n])}")
