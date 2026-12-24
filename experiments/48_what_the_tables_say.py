"""A closer look after 47, without rules.

  A  Does SmolLM2 spread the work over more lookers? The same with the best 1, 3,
     5, 8 and 12, still chosen on the countries only and judged on the states.
  B  Do the tables only know capitals? The same tables, other kinds of facts.
     Compared: 3 random other lookers.
  C  What do the tables make of a word? We read the highest words of the whole
     word list, also for words that are no country at all.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/48_what_the_tables_say.py
"""

import importlib
import random

import torch

from lab import STAGES, model, tokenizer
from parts import HEADS, looker_adds
from which_model import NAME

m = importlib.import_module("47_open_the_lookers")
others = m.others


@torch.no_grad()
def main():
    c = m.look_at("capital")
    points = m.brought(c).flatten()
    best = [divmod(i, HEADS) for i in points.topk(12).indices.tolist()]
    strength = {x: (lambda y: (y - others(y)).norm(dim=-1).mean())(looker_adds(c["looks"], *x)) for x in [(n, h) for n in range(STAGES // 2, STAGES) for h in range(HEADS)] + best}

    def tables(lookers, x, usual=None):
        x = x - (others(x) if usual is None else usual)
        return sum(o / o.norm(dim=-1).mean() * strength[n, h] for n, h in lookers for o in [m.through(n, h, x)])

    states = {"with examples": m.look_at("state"), "without examples": m.look_at("state", m.PLAIN)}
    q = states["with examples"]
    x = m.after_layer_0(q["words"])
    print(f"{NAME}\nA. {'lookers':10}{'own capital nearest (states)':>30}{'state capitals lost: with':>28}{'without examples':>18}")
    for k in (1, 3, 5, 8, 12):
        print(f"   {k:<10}{m.nearest_own(tables(best[:k], x), q['d'], q['t']):30.0%}{m.without(states['with examples'], best[:k]):28.0%}{m.without(states['without examples'], best[:k]):18.0%}")

    rng = random.Random(0)
    pool = [y for y in strength if y not in best[:3]]
    print("B. own answer nearest, best 3 / 3 random / luck")
    for kind in m.KINDS:
        o = m.look_at(kind)
        x = m.after_layer_0(o["words"])
        rnd = sum(m.nearest_own(tables(rng.sample(pool, 3), x), o["d"], o["t"]) for _ in range(20)) / 20
        print(f"   {kind:10}{m.nearest_own(tables(best[:3], x), o['d'], o['t']):6.0%} / {rnd:.0%} / {1 / len(o['words']):.0%}")

    print("C. the highest words of the whole list, best 3 tables")
    words = [w for w in "France Japan Egypt Texas Ohio Colorado Microsoft Einstein Shakespeare football piano doctor bread Christmas".split() if len(tokenizer(" " + w).input_ids) == 1]
    usual = m.after_layer_0(m.s.NOUNS[:12] + [y for y in q["words"][:12]] + c["words"][:12]).mean(0)
    table = model.lm_head.weight
    score = tables(best[:3], m.after_layer_0(words), usual) * model.model.norm.weight @ (table - table.mean(0)).T
    for w, row in zip(words, score):
        print(f"   {w:12}" + ", ".join(tokenizer.decode(i).strip() for i in row.topk(12).indices))


if __name__ == "__main__":
    main()
