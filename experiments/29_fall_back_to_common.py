"""Without thinkers 19 to 22, does the model fall back to common words?

The guess from 28: late in the calculation the model leans towards common words,
and these thinkers push towards the special word that fits here.

The trap: disturb a rare answer in ANY way and the new one is probably more
common. So we also switch off four other groups of four thinkers, and compare
at equally large damage.

2000 new sentences (none from 24 or 28), cut at a random place after 12 pieces,
whatever the answer is. "Switched off" = the four thinkers give their average at
the last word. How common a piece is: how often it occurs in our Wikipedia text.

Rules, fixed before running. The guess holds only if BOTH are true:
  1. When the answer changes, the new one is more common in >= 2/3 of the cases.
  2. The new answer is at least twice as common (0.3 on the log scale) as after
     equal damage elsewhere. Pairs: both answers changed, the old answers equally
     common (within a factor 2), the share of chance lost within 10 points.
     Shuffled pairs reach the difference in < 1% of 1000 tries.
Also shown: what the runner-up of the untouched model would give, each other
group on its own, "nothing" instead of the average, and the thinkers of another
sentence (as large as the real ones, but about something else).

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/29_fall_back_to_common.py
    .venv/Scripts/python.exe experiments/29_fall_back_to_common.py report
"""

import importlib
import random
import sys
from collections import Counter, defaultdict

import torch

from lab import device, model, read, tokenizer
from parts import read_parts, swap_parts

m = importlib.import_module("24_let_numbers_group")
SAVED = m.SAVED.with_name("fall_back.pt")
LATE = "19-22"
GROUPS = {f"{a}-{a + 3}": list(range(a, a + 4)) for a in (3, 7, 11, 15, 19)}
OTHERS = [g for g in GROUPS if g != LATE]


def new_sentences(old, start=7000):
    """The 2000 sentences, grouped by length, and how common every piece is (log 10 of the count)."""
    used = {tuple(x[:12]) for x in old.tolist()}
    rows, count = [], Counter()
    texts = [t for _, t in importlib.import_module("08_ordinary_text").sentences()]
    for at in range(0, len(texts), 1000):
        for ids in tokenizer(texts[at : at + 1000]).input_ids:
            count.update(ids)
            if 16 <= len(ids) <= 40 and tuple(ids[:12]) not in used:
                rows.append(ids)
    random.Random(28).shuffle(rows)  # the order of 28, which used the first 7000
    rng = random.Random(29)
    cases = sorted((r[: rng.randrange(12, len(r))] for r in rows[start : start + 2000]), key=len)
    by_length = defaultdict(list)
    for c in cases:
        by_length[len(c)].append(c)
    return by_length, torch.tensor([count[i] + 1.0 for i in range(model.config.vocab_size)], device=device).log10()


def measure():
    old = torch.load(m.SAVED, weights_only=False)["ids"]
    by_length, log_common = new_sentences(old)
    usual = sum(read_parts(old[at : at + 32].to(device))[1].sum(0) for at in range(0, len(old), 32)) / len(old)
    out = defaultdict(list)
    for some in by_length.values():
        for at in range(0, len(some), 32):
            ids = torch.tensor(some[at : at + 32], device=device)
            held, chance = read(ids)
            top = chance.topk(2)
            old_answer = top.indices[:, :1]
            out["old"].append(old_answer[:, 0].cpu())
            out["second"].append(top.indices[:, 1].cpu())
            out["sure"].append(top.values[:, 0].exp().cpu())
            out["lean before"].append((chance.exp() @ log_common).cpu())
            average = usual.expand(len(ids), -1, -1)
            versions = {g: (average, n) for g, n in GROUPS.items()}
            versions["nothing"] = (torch.zeros_like(average), GROUPS[LATE])
            if len(ids) > 1:
                versions["other sentence"] = (read_parts(ids)[1].roll(1, 0), GROUPS[LATE])
            for v, (thoughts, n) in versions.items():
                now = swap_parts(held, None, thoughts, [], n)
                out[v, "new"].append(now.argmax(-1).cpu())
                out[v, "lost"].append((1 - (now.gather(1, old_answer) - top.values[:, :1])[:, 0].exp()).clamp(-1, 1).cpu())
                out[v, "lean"].append((now.exp() @ log_common).cpu())
            if len(ids) == 1:
                for k, x in (("new", old_answer[:, 0].cpu()), ("lost", torch.zeros(1)), ("lean", out["lean before"][-1])):
                    out["other sentence", k].append(x)
    s = {k: torch.cat(v) for k, v in out.items()}
    s["common"] = log_common.cpu()
    torch.save(s, SAVED)


def pairs_of(s, group, late=LATE):
    """Pairs with equal damage: a case without the late group, and one without the other group."""
    old = s["common"][s["old"]]
    a, b = ((s[g, "new"] != s["old"]).nonzero()[:, 0] for g in (late, group))
    far = (s[late, "lost"][a][:, None] - s[group, "lost"][b]).abs()
    also = (old[a][:, None] - old[b]).abs()
    ok = (far <= 0.10) & (also <= 0.301)
    i, j = ok.nonzero().T
    order = (far[i, j] / 0.10 + also[i, j] / 0.301).argsort()
    used_a, used_b, pairs = set(), set(), []
    for x, y in zip(a[i[order]].tolist(), b[j[order]].tolist()):
        if x not in used_a and y not in used_b:
            used_a.add(x)
            used_b.add(y)
            pairs.append((x, y))
    return pairs


def report():
    s = torch.load(SAVED, weights_only=False)
    common, old = s["common"], s["common"][s["old"]]
    print(f"{len(old)} new sentences. Median times the old answer occurs in the text: {10 ** old.median():,.0f}\n")
    print(f"{'switched off':26}{'changed':>8}{'new one is more common':>24}{'times as common (median)':>26}{'whole leaning':>15}")
    share = {}
    for v in [*GROUPS, "nothing", "other sentence"]:
        ch = s[v, "new"] != s["old"]
        step = (common[s[v, "new"]] - old)[ch]
        share[v] = (step > 0).float().mean().item()
        print(f"{ {'nothing': '19-22, adding nothing', 'other sentence': '19-22, other sentence'}.get(v, v):26}{ch.float().mean():8.0%}{share[v]:24.0%}{10 ** step.median():26.1f}{(s[v, 'lean'] - s['lean before']).mean():+15.2f}")
    ch = s[LATE, "new"] != s["old"]
    step = (common[s["second"]] - old)[ch]
    print(f"{'(its own runner-up)':26}{'':8}{(step > 0).float().mean():24.0%}{10 ** step.median():26.1f}")
    print(f"   The new answer without 19-22 IS the old runner-up in {(s[LATE, 'new'] == s['second'])[ch].float().mean():.0%}")

    print("\nBy how common the old answer was: answer changed / new one more common, without 19-22 and without 15-18")
    for a, b in ((0, 100), (100, 1000), (1000, 10000), (10000, 10**9)):
        me = (old >= torch.tensor(a + 1.0).log10()) & (old < torch.tensor(b + 1.0).log10())
        line = f"   {a:>6,} to {b:,} times" if b < 10**9 else f"   over {a:,} times"
        line = f"{line:28}{me.sum():5} answers"
        for v in (LATE, "15-18"):
            c = me & (s[v, "new"] != s["old"])
            line += f"   {v}: {c.sum() / me.sum():4.0%} / {(common[s[v, 'new']] > old)[c].float().mean():4.0%}"
        print(line)

    print("\nEqual damage: how common is the new answer, late group against the others")
    gaps, taken = {}, None
    for g in OTHERS:
        p = torch.tensor(pairs_of(s, g)).view(-1, 2)
        gaps[g] = common[s[LATE, "new"]][p[:, 0]] - common[s[g, "new"]][p[:, 1]]
    # Rule 2: every late case once, against the average of the groups it could be paired with.
    per_case = defaultdict(list)
    for g in OTHERS:
        for (x, _), d in zip(pairs_of(s, g), gaps[g].tolist()):
            per_case[x].append(d)
    gaps["all four"] = torch.tensor([sum(d) / len(d) for d in per_case.values()])
    for g, gap in gaps.items():
        flips = torch.randint(0, 2, (1000, len(gap)), generator=torch.Generator().manual_seed(0)) * 2 - 1
        luck = ((flips * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()
        margin = gap[torch.randint(len(gap), (2000, len(gap)), generator=torch.Generator().manual_seed(1))].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
        print(f"   against {g:9}{len(gap):5} pairs   {10 ** gap.mean():5.2f} times as common (95% margin {10 ** margin[0]:.2f} to {10 ** margin[1]:.2f}), shuffled {luck:.1%}")
    one, two = share[LATE] >= 2 / 3, gaps["all four"].mean().item() >= 0.3 and luck < 0.01
    print(f"\n-> rule 1 {'passes' if one else 'FAILS'}, rule 2 {'passes' if two else 'FAILS'}: the guess {'HOLDS' if one and two else 'does NOT hold'}")


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    report()
