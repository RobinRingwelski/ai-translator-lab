"""Do named cells switch each other on? From "sat" to furniture, link by link (Qwen only).

The guess in NOTES (55): 16/4827 (sat) -> 16/1411 (after sitting) -> 19/1111 (furniture) -> mat.

THE GUESS IS WRONG AT ITS FIRST ARROW, and we know that without running anything. In a layer the
lookers go first, then all cells of the thinker read the same list of numbers at the same moment.
What a cell adds is seen from the next layer on. So at one word a cell of layer 16 cannot touch
another cell of layer 16; and other words are only reached by the lookers of layer 17 and later.
16/4827 can never switch on 16/1411, at any word. What is left, and what we test:

    16/4827 at the verb ("sat")  --(lookers of 17, 18, 19)-->  19/1111 at the last word   LINK 1
    16/1411 at the last word     --(same word, layers 17-19)->  19/1111 at the last word   LINK 2
    19/1111 at the last word     ---------------------------->  furniture words             LINK 3

So not a chain of three but two cells side by side that may both feed a third. What switches on
16/1411 lies earlier, and is not one of our named cells: this experiment does not look for it.

Sentences: 28 pairs written by hand before seeing any value in them. The two of a pair differ in one
piece, the verb: "The tired nurse sat on the" / "The tired nurse worked on the". 16 with sitting,
12 with lying or sleeping. The name of 16/4827 speaks of sit and stand, not of lying: link 1 and
the whole are judged on the 16, links 2 and 3 on all 28. "The cat sat on the" was studied
before, so it is printed as an illustration and counts for nothing.
Furniture words: bed, couch, sofa, chair, bench, stool (from the names, as in 55b). Not "mat":
the furniture cell does not push it in particular (55). Measured as log of their summed chance.

  off   in the sitting sentence the early cell is set to its usual average. How far does the later one fall?
  in    in the other sentence the early cell gets the value it has in the sitting one. How far does it rise?
  share both as part of the gap: the later one in the sitting sentence minus in the other.
        Summed over the pairs before dividing, so a pair with a tiny gap cannot blow up.
  luck  the same with 40 FIXED rivals: other cells of that layer at that word, each the same cell in every
        pair, as the named one is. First all pairs are read and only the cells' own values are looked at. The
        40 whose change (off: to the average, in: between the two sentences), times the size of their
        pattern, is on average over the pairs of the rule closest to that of the named cell are the rivals,
        chosen per link and per way. Then, in every pair, a rival is changed in the direction of its own change
        there, stretched until it pushes exactly as hard as the named cell does in that pair.
        If its own change there pushes less than a tenth as hard, its direction says nothing: then it gets
        the direction of its average change over the pairs. It is still stretched, so no rival
        gets away with doing nothing. How often that happens is printed.
  ways  no rule, only told: everything reacts / later cells held at their real value, so only lookers pass it
        on / later cells and lookers held, so only the direct push is left / one layer of lookers free.

Rules, fixed before the first run:
  A link can be judged only if the early AND the later one are higher in the sitting sentences than in the
  others (95% margin over the pairs above 0). If not: "cannot be judged", and that is not a success.
  1, 2, 3. A link is true if BOTH for off and in: the share is >= 10%, more than each of the 40 rivals,
     and the margin of (share - average rival) is above 0.
     Only off true: needed, but not enough alone. Only in true: it can do it, but others do it as well.
     Neither: the two cells are on together, but one does not switch on the other in any way that counts.
  4. The whole, on the 16: 16/4827 (verb) and 16/1411 (last word) both off
     a. the furniture words lose >= 10% of their gap, more than with each of 40 fixed
        pairs of rivals (rival k of the one with rival k of the other, chosen on the 16), margin above 0, and
     b. at least half of that loss is gone when 19/1111 is kept at its real value, and more than when
        any of 40 fixed cells of layer 19 is kept instead (on average over the 16 as far from
        their usual value as 19/1111).
(Changed after review, before any judged sentence was run: the rivals were drawn anew in every pair, so their
oddities averaged out while those of the named cell did not. Bars and sentences are unchanged.)
(Corrected AFTER the run: "higher" means more strongly on. 16/4827 is on when its number goes DOWN (55), and
the first version of judge looked for up, so it called link 1 "cannot be judged". With the right direction
link 1 can be judged, and is not true. Nothing else changed: not the bars, not the measurements.)
The corrected picture holds only if 1, 2, 3 and 4 are all true.
  1 not, the others true: a chain of two, 16/1411 -> 19/1111 -> furniture; "sat" gets in by another way.
  2 not: 16/1411 only stands next to it. 3 not: the furniture cell does not do what we call it.
  1, 2, 3 true, 4b not: the links exist, but most of what the early cells do to the answer goes around 19/1111.
  1 and 2 not: these names are no chain at all; three cells that react to the same thing.
Expected by Claude: 2 and 3 true, 1 not true (the direct push of 16/4827 is on odd pieces, and its
effect in the cat sentence was small), 4b not true.

Does NOT show, whatever comes out: how "mat" itself is made, what switches on the early cells, that
other cells do not matter more, anything about other words than "on the" or other AIs. A value put in from
another sentence, or an average, may be something the AI never holds in real life.

Run from the project folder, about 5 minutes on the card:
    .venv/Scripts/python.exe experiments/60_follow_the_chain.py measure|judge
"""

import importlib
import sys

import torch

from cool import rest
from lab import STAGES, device, layers, model
from which_model import SAVES

b = importlib.import_module("53_a_dictionary_of_cells")

# (sentence, the verb that turns it into its partner)
SIT = [("The tired nurse {} on the", "sat", "worked"), ("My uncle usually {} on the", "sits", "works"),
       ("Two teenagers were {} on the", "sitting", "walking"), ("After lunch we {} on the", "sat", "walked"),
       ("The judge was already {} on the", "seated", "focused"), ("Please do not {} on the", "sit", "write"),
       ("Anna {} quietly on the", "sat", "worked"), ("The visitors could {} on the", "sit", "dance"),
       ("The king {} alone on the", "sat", "walked"), ("Our neighbour {} every evening on the", "sits", "works"),
       ("The little girl was {} on the", "sitting", "painting"), ("The musicians {} together on the", "sat", "worked"),
       ("He came home and {} on the", "sat", "knocked"), ("The old lady likes to {} on the", "sit", "walk"),
       ("A stranger was {} beside me on the", "sitting", "walking"), ("The waiter finally {} on the", "sat", "knocked")]
LIE = [("The sick boy {} on the", "lay", "worked"), ("Maria was {} on the", "lying", "writing"),
       ("The puppy {} on the", "slept", "played"), ("He likes to {} on the", "lie", "write"),
       ("The baby was {} on the", "sleeping", "playing"), ("My brother {} all day on the", "lies", "works"),
       ("She {} for hours on the", "lay", "worked"), ("The wounded soldier {} on the", "rested", "walked"),
       ("The twins were {} together on the", "sleeping", "playing"), ("Grandpa often {} on the", "sleeps", "works"),
       ("The exhausted runner {} quietly on the", "lay", "walked"), ("I want to {} down on the", "lie", "write")]
CAT = [("The cat {} on the", "sat", "played")]
WORDS = [" bed", " couch", " sofa", " chair", " bench", " stool"]
VERB, PLACE_CELL, FURNITURE = (16, 4827), (16, 1411), (19, 1111)
NAMED = {VERB, PLACE_CELL, FURNITURE}
DIRECTION = {VERB: -1, PLACE_CELL: 1, FURNITURE: 1}  # on when the number goes up (1) or down (-1), from 55
DRAWS, LEAST, SILENT = 40, 0.10, 0.10
AFTER16, AFTER19 = tuple(range(17, STAGES)), tuple(range(20, STAGES))
PLACE = SAVES / "chain_60.pt"


def pairs(some):
    """[sitting sentence, the other one, place of the verb]."""
    out = []
    for frame, one, two in some:
        texts = frame.format(one), frame.format(two)
        a, z = b.rows_of(texts)
        out.append((*texts, next(i for i in range(len(a)) if a[i] != z[i])))
    return out


@torch.no_grad()
def real_run(ids):
    """What every cell ("cells", [word, cell]), every thinker and every lookers' step gives, per layer."""
    out, handles = {"cells": {}, "thinkers": {}, "lookers": {}}, []
    first = lambda x: x[0] if isinstance(x, tuple) else x
    for n, layer in enumerate(layers):
        handles += [layer.mlp.down_proj.register_forward_pre_hook(lambda _m, a, n=n: out["cells"].__setitem__(n, a[0][0].cpu())),
                    layer.mlp.register_forward_hook(lambda _m, _a, o, n=n: out["thinkers"].__setitem__(n, o)),
                    layer.self_attn.register_forward_hook(lambda _m, _a, o, n=n: out["lookers"].__setitem__(n, first(o)))]
    try:
        model(torch.tensor([ids], device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out


@torch.no_grad()
def run(ids, real, versions, watch, thinkers=(), lookers=()):
    """Several versions of one sentence. A version = {(layer, cell, word): value}.

    thinkers, lookers: layers that keep giving what they gave in the real run.
    Back: the watched cells [version, (layer, cell, word)], as calculated (before any change to them), and the log-chances.
    """
    seen, handles = {}, []

    def change(n):
        def f(_m, args):
            new = args[0].clone()
            for k, (layer, c, at) in enumerate(watch):
                if layer == n:
                    seen[k] = new[:, at, c].clone()
            for i, v in enumerate(versions):
                for (layer, c, at), x in v.items():
                    if layer == n:
                        new[i, at, c] = float(x)
            return (new,)
        return f

    def keep(kind, n):
        def f(_m, _a, o):
            old = real[kind][n].to(device)
            return (old.expand_as(o[0]), *o[1:]) if isinstance(o, tuple) else old.expand_as(o)
        return f

    for n in {k[0] for v in versions for k in v} | {w[0] for w in watch}:
        handles.append(layers[n].mlp.down_proj.register_forward_pre_hook(change(n)))
    handles += [layers[n].mlp.register_forward_hook(keep("thinkers", n)) for n in thinkers]
    handles += [layers[n].self_attn.register_forward_hook(keep("lookers", n)) for n in lookers]
    try:
        chance = model(torch.tensor([ids] * len(versions), device=device), use_cache=False).logits[:, -1].log_softmax(-1)
    finally:
        for h in handles:
            h.remove()
    values = torch.stack([seen[k] for k in range(len(watch))], 1).cpu() if watch else torch.empty(len(versions), 0)
    return values, chance.cpu()


def pattern_size(n):
    return layers[n].mlp.down_proj.weight.detach().norm(dim=0).cpu()


def rivals(n, cell, changes):
    """The 40 fixed rivals of a cell: [(cell, direction of its average change)]. changes: [pair, cell], own changes."""
    push = changes.abs().mean(0) * pattern_size(n)
    near = [i for i in (push - push[cell]).abs().argsort().tolist() if (n, i) not in NAMED and push[i] > 0][:DRAWS]
    return [(i, 1.0 if changes[:, i].mean() >= 0 else -1.0) for i in near]


def stretched(n, cell, change, some):
    """In one pair: how much every rival changes, so that it pushes as hard as the cell itself. change: [cell].

    Also how many had to take the direction of their average.
    """
    push = change * pattern_size(n)
    wanted, out, silent = push[cell].abs().item(), [], 0
    for i, usually in some:
        quiet = push[i].abs().item() < SILENT * wanted
        silent += quiet
        out.append((usually if quiet else push[i].sign().item()) * wanted / pattern_size(n)[i].item())
    return out, silent


def first_pass(some):
    """Only the cells' own values, before anything is changed: per pair {named cell: [its layer in sentence one, in two]}."""
    out = []
    for one, two, at in some:
        real = [real_run(ids)["cells"] for ids in b.rows_of((one, two))]
        out.append({c: [r[c[0]][at if c == VERB else -1].clone() for r in real] for c in NAMED})
    return out


def own_change(way, cell, values, usual):
    """What every cell of the layer would do by itself: go to its average, or to its value in the sitting sentence."""
    one, two = values[cell]
    return usual[cell[0]] - one if way == "off" else one - two


def choose(sit, lie, usual):
    """All rivals, from the first pass alone."""
    out = {}
    for way in ("off", "in"):
        for name, cell, some in (("link 1", VERB, sit), ("link 2", PLACE_CELL, sit + lie), ("link 3", FURNITURE, sit + lie),
                                 ("whole 1", VERB, sit), ("whole 2", PLACE_CELL, sit)):
            out[name, way] = rivals(*cell, torch.stack([own_change(way, cell, v, usual) for v in some]))
        side = 0 if way == "off" else 1
        out["kept", way] = rivals(*FURNITURE, torch.stack([usual[19] - v[FURNITURE][side] for v in sit]))
    return out


def furniture(chance):
    ids = [b.tokenizer(w).input_ids for w in WORDS]
    assert all(len(i) == 1 for i in ids)
    return chance[:, [i[0] for i in ids]].logsumexp(1)


def one_pair(one, two, at, usual, chosen, answer=None):
    """Everything we need of one pair. Falls and rises are written so that + means: as the link says."""
    texts, last, out = b.rows_of((one, two)), len(b.rows_of((one,))[0]) - 1, {"text": one}
    real = [real_run(ids) for ids in texts]
    score = (lambda chance: chance[:, answer]) if answer is not None else furniture
    spot = {VERB: at, PLACE_CELL: last, FURNITURE: last}
    watch = [(*FURNITURE, last), (*PLACE_CELL, last)]
    value = lambda side, cell: real[side]["cells"][cell[0]][spot[cell]]
    plain = [run(ids, r, [{}], watch) for ids, r in zip(texts, real)]
    out["on"] = {c: [value(side, c)[c[1]].item() for side in (0, 1)] for c in NAMED}
    out["later gap"] = {"cell": (plain[0][0][0, 0] - plain[1][0][0, 0]).item(),
                        "words": (score(plain[0][1]) - score(plain[1][1])).item()}

    def changed(name, way, cell):
        """The cell itself and its 40 rivals, as versions."""
        side, (n, c) = (0 if way == "off" else 1), cell
        now, some = value(side, cell), chosen[name, way]
        change = own_change(way, cell, {cell: [value(0, cell), value(1, cell)]}, usual)
        by, silent = stretched(n, c, change, some)
        out["silent", name, way] = silent
        return [{(n, c, spot[cell]): (now + change)[c].item()}] + [{(n, i, spot[cell]): now[i].item() + x} for (i, _), x in zip(some, by)]

    def effect(way, versions, target, extra=None, **held):
        side, sign = (0, -1) if way == "off" else (1, 1)
        keep = extra or {}
        values, chance = run(texts[side], real[side], [{}] + [{**v, **keep} for v in versions], watch, **held)
        assert (values[1:, 1] - values[0, 1]).abs().max() < 1e-2 or any(k[0] < 16 for v in versions for k in v)  # layer 16 cannot touch layer 16
        x = values[:, 0] if target == "cell" else score(chance)
        return sign * (x[1:] - x[0])

    for name, cell, target, after in (("link 1", VERB, "cell", AFTER16), ("link 2", PLACE_CELL, "cell", AFTER16), ("link 3", FURNITURE, "words", AFTER19)):
        out[name] = {}
        for way in ("off", "in"):
            versions = changed(name, way, cell)
            out["used", name, way] = [next(iter(v))[:2] for v in versions]
            ways = {"lookers only": {"thinkers": after}, "direct": {"thinkers": after, "lookers": after}}
            if target == "cell":
                ways |= {f"lookers of {n} only": {"thinkers": after, "lookers": [k for k in after if k != n]} for n in (17, 18, 19)}
            out[name][way] = {"all": effect(way, versions, target),
                              "ways": {k: effect(way, versions[:1], target, **held)[0].item() for k, held in ways.items()}}
    # the whole: both early cells, and the same with 19/1111 (or another cell of layer 19) kept at its real value
    for way in ("off", "in"):
        two_cells = [{**v, **w} for v, w in zip(changed("whole 1", way, VERB), changed("whole 2", way, PLACE_CELL))]
        side = 0 if way == "off" else 1
        here = real[side]["cells"][19][last]
        others = [c for c, _ in chosen["kept", way]]
        out["whole", way] = effect(way, two_cells, "words")
        out["kept", way] = torch.cat([effect(way, two_cells[:1], "words", {(19, c, last): here[c].item()}) for c in [FURNITURE[1]] + others])
    # only told: the early cells at other words
    out["also"] = {f"{n}/{c} at word {j - last}": effect("off", [{(n, c, j): usual[n, c].item()}], "cell")[0].item()
                   for n, c in (VERB, PLACE_CELL) for j in range(at, last + 1)}
    return out


def margin(top, under):
    """95% margin of sum(top) / sum(under) when the pairs are drawn again. under=None: of the average of top."""
    pick = torch.randint(len(top), (4000, len(top)), generator=torch.Generator().manual_seed(0))
    x = top[pick].mean(1) if under is None else top[pick].sum(1) / under[pick].sum(1)
    return x.quantile(torch.tensor([0.025, 0.975], dtype=x.dtype)).tolist()


def verdict(own, luck, gap):
    """own: [pair], luck: [pair, draw], gap: [pair]. "true" is None when there is no gap to explain."""
    own, luck, gap = own.double(), luck.double(), gap.double()
    share, draws = (own.sum() / gap.sum()).item(), luck.sum(0) / gap.sum()
    if margin(gap, None)[0] <= 0:
        return {"share": share, "best": float("nan"), "luck": float("nan"), "margin": [float("nan")] * 2, "true": None}
    m = margin(own - luck.mean(1), gap)
    return {"share": share, "best": draws.max().item(), "luck": draws.mean().item(), "margin": m,
            "true": share >= LEAST and share > draws.max().item() and m[0] > 0}


def measure():
    usual = torch.load(SAVES / "cells_54.pt")["usual"].float()
    out = {"sit": [], "lie": [], "cat": []}
    chosen = choose(first_pass(pairs(SIT)), first_pass(pairs(LIE)), usual)
    out["chosen"] = chosen
    rest()
    mat = b.tokenizer(" mat").input_ids
    assert len(mat) == 1
    for name, some in (("sit", SIT), ("lie", LIE), ("cat", CAT)):
        for p in pairs(some):
            out[name].append(one_pair(*p, usual, chosen, mat[0] if name == "cat" else None))
            torch.save(out, PLACE)
            print(f"{name}: {p[0]!r} done", flush=True)
            rest()


def more_on(cell, some):
    """How much more strongly the cell is on in the sitting sentence, per pair, whichever way it is on."""
    return DIRECTION[cell] * torch.tensor([p["on"][cell][0] - p["on"][cell][1] for p in some])


def told(v):
    word = {True: "true", False: "NOT true", None: "cannot be judged"}[v["true"]]
    return f"share {v['share']:.0%}, 40 fixed rivals: average {v['luck']:.0%}, best {v['best']:.0%}, margin of the difference {v['margin'][0]:+.0%} to {v['margin'][1]:+.0%} -> {word}"


def judge():
    s, verdicts = torch.load(PLACE), {}
    assert len(s["sit"]) == len(SIT) and len(s["lie"]) == len(LIE)
    everyone = s["sit"] + s["lie"]
    for name, cell, target, some in (("link 1", VERB, "cell", s["sit"]), ("link 2", PLACE_CELL, "cell", everyone), ("link 3", FURNITURE, "words", everyone)):
        gap = torch.tensor([p["later gap"][target] for p in some])
        early = more_on(cell, some)
        on = margin(early, None)[0] > 0
        print(f"\n{name}: {cell[0]}/{cell[1]} differs by {early.mean():.2f} on average, the later one by {gap.mean():.2f}{'' if on else ' (the early cell is not higher after sitting)'}")
        ok = []
        for way in ("off", "in"):
            x = torch.stack([p[name][way]["all"] for p in some])
            v = verdict(x[:, 0], x[:, 1:], gap)
            v["true"] = v["true"] if on else None
            ok.append(v["true"])
            print(f"  {way:3} {told(v)}")
            print(f"      rivals that took their average direction: {sum(p['silent', name, way] for p in some) / DRAWS / len(some):.0%}")
            for k in some[0][name][way]["ways"]:
                print(f"      {k}: {sum(p[name][way]['ways'][k] for p in some) / gap.sum().item():.0%}")
        verdicts[name] = None if None in ok else all(ok)
        if name != "link 1":
            for part in ("sit", "lie"):
                g = sum(p["later gap"][target] for p in s[part])
                print(f"  {part} only: " + ", ".join(f"{way} {sum(p[name][way]['all'][0].item() for p in s[part]) / g:.0%}" for way in ("off", "in")))
    some = s["sit"]
    gap = torch.tensor([p["later gap"]["words"] for p in some])
    print("\nthe whole, both early cells")
    for way in ("off", "in"):
        x, kept = (torch.stack([p[k, way] for p in some]) for k in ("whole", "kept"))
        v = verdict(x[:, 0], x[:, 1:], gap)
        gone = 1 - kept.sum(0) / x[:, 0].sum()  # part of the effect that disappears when this cell is kept
        through = gone[0].item() >= 0.5 and (gone[0] > gone[1:].max()).item()
        print(f"  {way:3} {told(v)}\n      through 19/1111: {gone[0]:.0%} (other cells of layer 19: average {gone[1:].mean():.0%}, most {gone[1:].max():.0%})")
        if way == "off":
            verdicts["whole a"], verdicts["whole b"] = v["true"], through if v["true"] else None
    print("\nonly told, fall of 19/1111 in the sitting sentences, by cell and word before the last (0 = last):")
    cell_gap = sum(p["later gap"]["cell"] for p in some)
    for k in sorted({k for p in some for k in p["also"]}):
        has = [p["also"][k] for p in some if k in p["also"]]
        print(f"  {k}: {sum(has) / cell_gap:.0%} of the gap of all, in {len(has)} sentences")
    print("\nillustration, counts for nothing: 'The cat sat on the' -> mat")
    for p in s["cat"]:
        for name, target in (("link 1", "cell"), ("link 2", "cell"), ("link 3", "words")):
            print(f"  {name}: gap {p['later gap'][target]:.2f}; " + ", ".join(f"{w} {p[name][w]['all'][0].item():+.2f} (others {p[name][w]['all'][1:].mean().item():+.2f})" for w in ("off", "in")))
    say = {True: "true", False: "NOT true", None: "cannot be judged"}
    print("\n-> " + ", ".join(f"{k} {say[v]}" for k, v in verdicts.items()))
    print("-> the corrected picture " + ("holds" if all(v is True for v in verdicts.values()) else "does NOT hold as a whole"))


if __name__ == "__main__":
    {"measure": measure, "judge": judge}[sys.argv[1]]()
