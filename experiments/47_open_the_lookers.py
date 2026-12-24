"""Do the fetching lookers turn France into Paris, or was it already there?

A looker passes on what it sees through one fixed table of numbers, the same for
every word. So we can take the table out of the sentence and feed it words.

  choose   the 3 lookers that bring most of "Paris itself" (45) to the last word,
           on the COUNTRIES, in the wording with examples
  judge    on US STATES, never used before: does the table turn Texas into Austin?
  words    from a text that has nothing to do with capitals ("Yesterday my
           neighbour talked about Texas"), as they are after layer 0

"Turned into" = among the capitals of all states, the own one is nearest to what
comes out. What lies in the directions of the states themselves (all of them) is
left out first, on both sides, so that nearness on the word map cannot do it.
Everything is minus the average of the other states. Capitals are what the untouched model answers.

Rules, fixed before running, needed in BOTH models (1 and 5: BOTH wordings):
  1. A few do it: the 3 lookers bring >= 50% of all "Paris itself" that the
     lookers bring (countries).
  2. The table translates: >= 50% of the states give their own capital. 3 random
     other lookers of the second half: at most half as many (average of 20 sets).
  3. It was not lying open before: read straight from the same words, without the
     table, <= 20%.
  4. Who does the work? The bare word from the word list through the same table:
     at most half as many as after layer 0 -> layer 0 has to prepare the word.
     At least 80% as many -> the table does it alone. Else both.
     (Not true or false, but a verdict.)
  5. It matters: if these 3 lookers bring nothing of their own, >= 50% of the
     state capitals are lost. With 3 random others: at most half as many.
What this cannot settle: layer 0 could write "Austin" in a code that only the
table can read. We could not tell that from a translation done in two halves.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/47_open_the_lookers.py
"""

import importlib
import random

import torch

from lab import LEAD, STAGES, device, layers, model, read, tokenizer
from parts import HEADS, SIZE, looker_adds, read_parts, swap_parts
from which_model import NAME

m = importlib.import_module("45_split_the_score")
s, others, share, unit = m.s, m.others, m.share, m.unit
STATES = """Texas California Florida Ohio Georgia Colorado Arizona Utah Nevada Oregon Michigan Illinois Virginia Alabama Alaska
 Hawaii Iowa Kansas Indiana Idaho Maine Maryland Massachusetts Minnesota Mississippi Missouri Montana Nebraska Oklahoma
 Pennsylvania Tennessee Vermont Washington Wisconsin Wyoming Arkansas Connecticut Delaware Kentucky Louisiana""".split()
KINDS = {**s.KINDS, "state": (*s.KINDS["capital"][:2], STATES)}  # our own list: the other experiments share s.KINDS
PLAIN = m.PLAIN["capital"]
NEUTRAL = "Yesterday my neighbour talked about {}"


def through(n, looker, x):
    """What the table of this looker makes of x: [word, number]. Without what is the same for every word."""
    a = layers[n].self_attn
    groups = a.v_proj.weight.shape[0] // SIZE
    g = looker // (HEADS // groups)
    seen = x * layers[n].input_layernorm.weight
    return seen @ a.v_proj.weight[g * SIZE : (g + 1) * SIZE].T @ a.o_proj.weight[:, looker * SIZE : (looker + 1) * SIZE].T


def nearest_own(x, d, t):
    """For how many words is the own answer the nearest, after leaving out the directions d of ALL the words?

    Leaving out only the word's own direction is not enough: the others come in
    through the average, and then a sloppy copy looks like a translation.
    """
    basis = torch.linalg.qr(d.T.double())[0]
    clean = lambda y: y.double() - y.double() @ basis @ basis.T
    return share(clean(x - others(x)) @ unit(clean(t)).T, torch.arange(len(x), device=x.device))


@torch.no_grad()
def look_at(kind, question=None):
    words, f, _ = s.usable(kind, question, KINDS)
    ids = torch.tensor([LEAD + tokenizer((question or KINDS[kind][0]).format(w)).input_ids for w in words], device=device)
    looks, thoughts = read_parts(ids)
    table = model.lm_head.weight
    w = torch.tensor([tokenizer(" " + x).input_ids[0] for x in words], device=device)
    d, own = unit(table[w] - others(table[w])), table[f["answer"]] - others(table[f["answer"]])
    return {"words": words, "f": f, "looks": looks, "thoughts": thoughts, "w": w, "d": d, "t": unit(own), "size": own.norm(dim=-1)}


@torch.no_grad()
def brought(q):
    """[layer, looker]: points of "the answer itself" that each looker brings to the last word."""
    f = q["f"]
    end = f["held"][:, -1, -1] + f["fetched"][:, -1] + f["thoughts"][:, -1]
    scale = model.model.norm(end) / end
    out = torch.zeros(STAGES, HEADS)
    for n in range(STAGES):
        for h in range(HEADS):
            x = looker_adds(q["looks"], n, h) * scale
            out[n, h] = (m.solve(x - others(x), q["d"], q["t"])[:, 1] * q["size"]).mean()
    return out


@torch.no_grad()
def without(q, lookers):
    """Share of the answers lost if these lookers bring only the average of the other words."""
    usual = others(q["looks"].flatten(1)).view_as(q["looks"])
    return 1 - share(swap_parts(q["f"]["held"], usual, q["thoughts"], lookers, []), q["f"]["answer"])


@torch.no_grad()
def after_layer_0(words):
    return read(torch.tensor([LEAD + tokenizer(NEUTRAL.format(w)).input_ids for w in words], device=device))[0][:, 1, -1]


def main():
    print(NAME)
    countries = {k: look_at("capital", q) for k, q in (("with examples", None), ("without examples", PLAIN))}
    points = {k: brought(q) for k, q in countries.items()}
    first = points["with examples"]
    chosen = [divmod(i, HEADS) for i in first.flatten().topk(3).indices.tolist()]
    part = {k: sum(p[x] for x in chosen).item() / p.sum().item() for k, p in points.items()}
    print("Chosen on the countries: " + ", ".join(f"layer {n} looker {h} ({first[n, h]:.1f} points)" for n, h in chosen))
    print("   next ones: " + ", ".join("layer {} looker {} ({:.1f})".format(*divmod(i, HEADS), first.flatten()[i]) for i in first.flatten().topk(8).indices.tolist()[3:]))

    strength = lambda n, h: (lambda x: (x - others(x)).norm(dim=-1).mean())(looker_adds(countries["with examples"]["looks"], n, h))

    def table_of(lookers, x):
        """The tables together, each as strong as it normally is for the countries."""
        x = x - others(x)
        return sum(o / o.norm(dim=-1).mean() * strength(n, h) for n, h in lookers for o in [through(n, h, x)])

    rng = random.Random(0)
    pool = [(n, h) for n in range(STAGES // 2, STAGES) for h in range(HEADS) if (n, h) not in chosen]
    sets = [rng.sample(pool, 3) for _ in range(20)]
    result = {}
    states = {k: look_at("state", q) for k, q in (("with examples", None), ("without examples", PLAIN))}
    for name, q in (("countries", countries["with examples"]), ("states", states["with examples"])):
        x, bare = after_layer_0(q["words"]), model.lm_head.weight[q["w"]]
        near = lambda y: nearest_own(y, q["d"], q["t"])
        r = result[name] = {
            "table": near(table_of(chosen, x)), "random": sum(near(table_of(c, x)) for c in sets) / 20, "straight": near(x),
            "bare": near(table_of(chosen, bare)), "each": [near(through(n, h, x - others(x))) for n, h in chosen]}
        print(f"\n{name} ({len(q['words'])}, luck {1 / len(q['words']):.0%}): own capital nearest")
        print(f"   after layer 0, through the 3 tables {r['table']:.0%} (each alone " + ", ".join(f"{e:.0%}" for e in r["each"]) + f"), 3 random lookers {r['random']:.0%}")
        print(f"   after layer 0, read straight {r['straight']:.0%}\n   the bare word through the 3 tables {r['bare']:.0%}")
    say = lambda q: ", ".join(f"{a}: {tokenizer.decode(b).strip()}" for a, b in list(zip(q["words"], q["f"]["answer"]))[:8])
    print("\nstates, what the untouched model says: " + say(states["with examples"]))
    lost = {k: (without(q, chosen), sum(without(q, c) for c in sets[:8]) / 8) for k, q in states.items()}
    lost_c = {k: without(q, chosen) for k, q in countries.items()}
    for k in states:
        print(f"{k}: the 3 bring {part[k]:.0%} of what lookers bring; without their own part lost: {lost[k][0]:.0%} of {len(states[k]['words'])} states (3 random: {lost[k][1]:.0%}), {lost_c[k]:.0%} of the countries")
    r = result["states"]
    ok = {1: min(part.values()) >= 0.5, 2: r["table"] >= 0.5 and r["random"] <= r["table"] / 2, 3: r["straight"] <= 0.2, 5: all(a >= 0.5 and b <= a / 2 for a, b in lost.values())}
    verdict = "layer 0 has to prepare the word" if r["bare"] <= r["table"] / 2 else "the table does it alone" if r["bare"] >= 0.8 * r["table"] else "both"
    print(f"\n-> {NAME}: " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in ok.items()) + f". Rule 4: {verdict}")


if __name__ == "__main__":
    main()
