"""Do our main findings hold in a second AI, made by others?

So far everything comes from one model. There, rare answers relied more on
thinkers 19 to 22 than common ones (28, 31), and what these thinkers do on
average pushed towards common words (30). Here the same questions for whatever
model LAB_MODEL names.

"19 to 22" means nothing in another model, so the model's own late group must be
found first. To keep that honest, there are three sets of up to 2000 Wikipedia
sentences each, with different articles:
  averages  only to calculate what the thinkers do on average
  choose    only to choose the late group
  judge     only to judge
Cut at a random place after 12 pieces, whatever the answer is. Pieces, and how
common they are, are counted again for every model. "Lost" = share of the chance
of the answer that is lost when ONE thinker is replaced at the last word,
averaged over the four of the group. Replaced by the fair average (half from
sentences with a rare answer, up to 1000 times in the text; half from sentences
with a common one, over 10,000 times) or by nothing.
Pairs: about equally sure (within 10 points), one answer at least 10 times as
common as the other.

Rules, fixed before running on any model:
  Choosing. Of all groups of four neighbours in the second half of the layers,
     take the one where rare loses most compared with common. What counts is the
     smaller of the two differences, fair average and nothing. Set "choose" only.
  A. "Rare answers rely more on a late group" holds if, on set "judge", rare
     loses >= 10 points more in that one group, shuffled < 1%, with BOTH the
     fair average and nothing.
  B. "What this group does on average pushes towards common words" holds if, on
     set "judge", going from nothing to the fair average moves the whole leaning
     by >= 0.2 (log scale), and by at least twice as much as for any other group
     of four. Here all four are replaced together. The other groups lie next to
     each other, counted from the late group to both sides, without thinkers 0
     to 2, as in 30.
  No verdict with fewer than 100 pairs, or fewer than 100 rare or 100 common
  answers for the averages.
  The method itself is checked on Qwen2.5-0.5B, where we know the answer: it must
  choose at least three of 19 to 22, and A and B must hold. If not, a failure on
  another model says nothing. (Not new evidence for Qwen: 28 to 31 already used
  sentences from this text.)
A rehearsal on Qwen with only 150 sentences per set (it chose 20-23) was run to
see that the program works. The rules were written before it and not changed.
Before measuring, it checks that our tools work on this model, and stops if not.

What it can NOT show: that all models do this (it is one more), or why. "Rare"
is counted in Wikipedia, not in what the model was trained on. And it does not
test the two rules of 29 (falling back to common words), which failed on Qwen.

Run from the project folder ("report" re-reads the measurements):
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/33_second_ai.py [report]
"""

import importlib
import random
import sys
import time
from collections import Counter, defaultdict

import torch

from which_model import DEFAULT, NAME, SAVES

SAVED = SAVES / "second_ai.pt"
SETS = ("averages", "choose", "judge")
FILLINGS = ("fair average", "nothing")
SENTENCES, BATCH, LEAST = 2000, 32, 100
RARE, COMMON = 3, 4  # log 10 of the times in the text: up to 1000, over 10,000


# --- Choosing and judging: only numbers, no model needed

def late_layers(stages):
    return list(range(stages // 2, stages))


def other_groups(first, stages):
    """The first layers of the other groups of four, next to the late group on both sides."""
    return sorted([*range(first - 4, 2, -4), *range(first + 4, stages - 3, 4)])


def pairs_of(sure, common):
    """Pairs of a rare and an at least 10 times as common answer, about equally sure. Every answer once, as in 31."""
    away = (sure[:, None] - sure).abs()
    i, j = ((away <= 0.10) & (common - common[:, None] >= 1)).nonzero().T
    taken, pairs = set(), []
    for k in away[i, j].argsort(stable=True).tolist():
        x, y = i[k].item(), j[k].item()
        if x not in taken and y not in taken:
            taken |= {x, y}
            pairs.append((x, y))
    return torch.tensor(pairs, dtype=torch.long).view(-1, 2)


def rare_minus_common(s):
    """Per pair, how much more the rare answer loses: [pair, late layer, filling]"""
    rare, common = pairs_of(s["sure"], s["common"]).T
    return s["lost"][rare] - s["lost"][common]


def four(gap):
    """The same per group of four neighbours: [pair, group, filling]"""
    return gap.unfold(1, 4, 1).mean(-1)


def choose_group(gap):
    """Which group of four: the largest difference that BOTH fillings show."""
    return four(gap).mean(0).amin(-1).argmax().item()


def luck(gap):
    """How often shuffled pairs give a difference this large."""
    flips = torch.randint(0, 2, (1000, len(gap)), generator=torch.Generator().manual_seed(0)) * 2 - 1
    return ((flips * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()


def rule_a(gap):
    """gap: [pair, filling] for the chosen group."""
    return all(gap[:, f].mean().item() >= 0.10 and luck(gap[:, f]) < 0.01 for f in range(len(FILLINGS)))


def rule_b(push, first):
    """push: how far the average moves the leaning, for the first layer of every group."""
    return push[first] >= 0.2 and push[first] >= 2 * max(p for g, p in push.items() if g != first)


# --- Measuring

def sentences_for(lab, keep_next=0):
    """The three sets, and how common every piece is (log 10 of the count). keep_next=1 leaves the piece after the cut in the row."""
    everything = [(a, t) for a, t in importlib.import_module("08_ordinary_text").sentences() if "<unk>" not in t]
    random.Random(33).shuffle(everything)  # the same order for every model
    rng, sets, count = random.Random(34), {k: [] for k in SETS}, Counter()
    for at in range(0, len(everything), 1000):
        some = everything[at : at + 1000]
        for (article, _), ids in zip(some, lab.tokenizer([t for _, t in some]).input_ids):
            count.update(ids)
            rows = sets[SETS[article % 3]]
            if 16 <= len(ids) <= 40 and len(rows) < SENTENCES:
                rows.append(lab.LEAD + ids[: rng.randrange(12, len(ids)) + keep_next])
    log_common = torch.tensor([count[i] + 1.0 for i in range(lab.model.config.vocab_size)], device=lab.device).log10()
    return sets, log_common


def batches(rows):
    by_length = defaultdict(list)
    for r in rows:
        by_length[len(r)].append(r)
    return [some[at : at + BATCH] for _, some in sorted(by_length.items()) for at in range(0, len(some), BATCH)]


def check_tools(lab, parts, ids):
    """Our tools assume an ordinary design. Stop if this model is built differently."""
    held, chance = lab.read(ids)
    looks, thoughts = parts.read_parts(ids)
    everyone = [(n, h) for n in range(lab.STAGES) for h in range(parts.HEADS)]
    same = lambda x: torch.allclose(x, chance, atol=1e-2)
    for stage in (0, 1, lab.STAGES // 2, lab.STAGES - 1):
        if not same(lab.carry_on(held[:, stage], stage)):
            raise SystemExit(f"STOP: carrying on from stage {stage} does not give the same answer in {NAME}.")
    if not same(parts.swap_parts(held, looks, thoughts, everyone, range(lab.STAGES))):
        raise SystemExit(f"STOP: putting its own parts back changes the answer in {NAME}.")
    from fingerprint import replace_thinkers
    half = thoughts.mean(0) / 2
    for which in ([0], [lab.STAGES // 2, lab.STAGES // 2 + 1], [lab.STAGES - 1]):
        slow = parts.swap_parts(held, None, half.expand(len(ids), -1, -1), [], which)
        if not torch.allclose(replace_thinkers(held, half, which), slow, atol=1e-2):
            raise SystemExit(f"STOP: the fast way of replacing thinkers is not exact in {NAME}.")
    for n in range(lab.STAGES - 1):
        after = held[:, n, -1] + sum(parts.looker_adds(looks, n, h) for h in range(parts.HEADS)) + thoughts[:, n]
        if (after - held[:, n + 1, -1]).norm() > 0.01 * held[:, n + 1, -1].norm():
            raise SystemExit(f"STOP: the parts of layer {n} do not add up in {NAME}.")
    print(f"The tools work on {NAME}: {lab.STAGES} layers, {parts.HEADS} lookers of {parts.SIZE} numbers, "
          f"{lab.model.config.hidden_size} numbers per piece, start marker {'in front' if lab.LEAD else 'not used'}.", flush=True)


def fair_average(lab, parts, rows, log_common):
    """What each thinker gives on average, half from rare and half from common answers: [layer, number]"""
    total, many = {}, Counter()
    for part in batches(rows):
        ids = torch.tensor(part, device=lab.device)
        common = log_common[lab.read(ids)[1].argmax(-1)]
        thoughts = parts.read_parts(ids)[1]
        for k, me in (("rare", common <= RARE), ("common", common > COMMON)):
            total[k] = total.get(k, 0) + thoughts[me].sum(0)
            many[k] += me.sum().item()
    print(f"Averages from {many['rare']} rare and {many['common']} common answers.", flush=True)
    if min(many["rare"], many["common"]) < LEAST:
        raise SystemExit("STOP: too few for a fair average, so no verdict.")
    return (total["rare"] / many["rare"] + total["common"] / many["common"]) / 2


def without(lab, rows, fill, log_common, groups):
    """Replace each group of thinkers: share of the chance lost and leaning, both [sentence, group, filling]."""
    from fingerprint import replace_thinkers

    out = defaultdict(list)
    for part in batches(rows):
        ids = torch.tensor(part, device=lab.device)
        held, chance = lab.read(ids)
        top = chance.max(-1)
        lost, lean = [], []
        for g in groups:
            for f in FILLINGS:
                now = replace_thinkers(held, fill[f], g)
                lost.append((1 - (now.gather(1, top.indices[:, None])[:, 0] - top.values).exp()).clamp(-1, 1))
                lean.append(now.exp() @ log_common)
        shape = lambda x: torch.stack(x, 1).unflatten(1, (len(groups), len(FILLINGS))).cpu()
        for k, v in (("lost", shape(lost)), ("lean", shape(lean)), ("sure", top.values.exp().cpu()),
                     ("common", log_common[top.indices].cpu()), ("lean before", (chance.exp() @ log_common).cpu())):
            out[k].append(v)
    return {k: torch.cat(v) for k, v in out.items()}


def measure():
    import lab
    import parts

    start = time.time()
    sets, log_common = sentences_for(lab)
    print("Sentences: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()), flush=True)
    check_tools(lab, parts, torch.tensor(max(batches(sets["averages"]), key=len)[:8], device=lab.device))
    usual = fair_average(lab, parts, sets["averages"], log_common)
    fill = {"fair average": usual, "nothing": torch.zeros_like(usual)}
    late = late_layers(lab.STAGES)
    s = {"model": NAME, "stages": lab.STAGES}
    for k in ("choose", "judge"):
        s[k] = without(lab, sets[k], fill, log_common, [[n] for n in late])
    enough = {k: len(pairs_of(s[k]["sure"], s[k]["common"])) for k in ("choose", "judge")}
    if min(enough.values()) < LEAST:
        raise SystemExit(f"STOP: too few pairs {enough}, so no verdict.")
    first = late[choose_group(rare_minus_common(s["choose"]))]
    s["groups"] = sorted([first, *other_groups(first, lab.STAGES)])
    s["together"] = without(lab, sets["judge"], fill, log_common, [list(range(g, g + 4)) for g in s["groups"]])
    s["first"] = first
    torch.save(s, SAVED)
    memory = f", at most {torch.cuda.max_memory_allocated() / 1e9:.1f} GB on the graphics card" if lab.device == "cuda" else ""
    print(f"Measured in {time.time() - start:.0f} s{memory}.", flush=True)


def report():
    s = torch.load(SAVED, weights_only=False)
    assert s["model"] == NAME, f"these measurements are from {s['model']}"
    late, first, span = late_layers(s["stages"]), s["first"], lambda g: f"{g}-{g + 3}"
    gaps = {k: rare_minus_common(s[k]) for k in ("choose", "judge")}
    print(f"\n{NAME}: how many points more a rare answer loses than an equally sure common one")
    print(f"{'':12}{'set choose':^26}{'set judge (only to look at)':^30}")
    print(f"{'thinkers':12}" + f"{'fair average':>14}{'nothing':>12}" * 2)
    for g in range(len(late) - 3):
        line = "".join(f"{100 * four(gaps[k])[:, g, f].mean():+{w}.1f}" for k in gaps for f, w in ((0, 14), (1, 12)))
        print(f"{span(late[g]):12}{line}{'   <- chosen' if late[g] == first else ''}")

    pairs = pairs_of(s["judge"]["sure"], s["judge"]["common"])
    mine = four(gaps["judge"])[:, late.index(first)]
    lost = s["judge"]["lost"][:, late.index(first) : late.index(first) + 4].mean(1)
    times = lambda x: f"{10 ** x.median():,.0f}"
    sure, common = s["judge"]["sure"], s["judge"]["common"]
    print(f"\nA. Thinkers {span(first)} on set judge: {len(pairs)} pairs, times in the text {times(common[pairs[:, 0]])} / {times(common[pairs[:, 1]])}, "
          f"sure {sure[pairs[:, 0]].mean():.0%} / {sure[pairs[:, 1]].mean():.0%}")
    for f, name in enumerate(FILLINGS):
        margin = mine[torch.randint(len(mine), (2000, len(mine)), generator=torch.Generator().manual_seed(1)), f].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
        print(f"   {name:14} rare loses {lost[pairs[:, 0], f].mean():4.0%}, common {lost[pairs[:, 1], f].mean():4.0%}: {100 * mine[:, f].mean():+.1f} points "
              f"(95% margin {100 * margin[0]:+.0f} to {100 * margin[1]:+.0f}), shuffled {luck(mine[:, f]):.1%}")

    t = s["together"]
    lean = (t["lean"] - t["lean before"][:, None, None]).mean(0)
    push = {g: (lean[i, 0] - lean[i, 1]).item() for i, g in enumerate(s["groups"])}
    print("\nB. How the whole leaning towards common words moves from nothing to the fair average, set judge")
    for i, g in enumerate(s["groups"]):
        print(f"   {span(g):7} nothing {lean[i, 1]:+.2f}   fair average {lean[i, 0]:+.2f}   the average moves it {push[g]:+.2f}{'   <- the late group' if g == first else ''}")

    a, b = rule_a(mine), rule_b(push, first)
    say = lambda x: "HOLDS" if x else "does NOT hold"
    print(f"\n-> A. rare answers rely more on thinkers {span(first)}: {say(a)}")
    print(f"-> B. their average pushes towards common words: {say(b)}")
    if NAME == DEFAULT:
        found = len(set(range(first, first + 4)) & {19, 20, 21, 22})
        print(f"-> The method finds {found} of the 4 thinkers we know: {'the method works' if found >= 3 and a and b else 'the method does NOT pass its check'}")


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    report()
