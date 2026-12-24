"""27 said: rarity, not content. Does that hold on new sentences, with whole words only?

The cleanest comparison in 27 (whole content words against grammar words that
are equally common) had only 60 pairs. Here are new sentences, cut at any place
after 12 pieces, one answer per sentence. Written after seeing 27.

Rules, fixed before running. Pairs are about equally sure (within 10 points).
"Lost" = average share of chance lost without thinker 19, 20, 21 or 22.
  1. equally common (within a factor 1.5), content against grammar words: if the
     95% margin of the difference lies within -10 and +10 points, being content
     plays no large part. If the difference is >= 10, it does. Else unclear.
  2. rare against at least 10 times as common: >= 10 points within content words,
     and more lost (shuffled < 1%) within grammar words too.

Run from the project folder:
    .venv/Scripts/python.exe experiments/28_rare_again.py
"""

import importlib
import random
from collections import Counter, defaultdict

import torch

from blank import kind_of_answer
from lab import device, model, read, tokenizer
from parts import read_parts, swap_parts

m = importlib.import_module("24_let_numbers_group")
LATE, SCAN, EACH_BAND = [19, 20, 21, 22], 7000, 160
BANDS = [(3, 30), (30, 300), (300, 1000), (1000, 3000), (3000, 10000), (10000, 10**9)]  # times in the text

old = torch.load(m.SAVED, weights_only=False)["ids"]
used = {tuple(x[:12]) for x in old.tolist()}
rows, count = [], Counter()
texts = [t for _, t in importlib.import_module("08_ordinary_text").sentences()]
for at in range(0, len(texts), 1000):
    for ids in tokenizer(texts[at : at + 1000]).input_ids:
        count.update(ids)
        if 16 <= len(ids) <= 40 and tuple(ids[:12]) not in used:
            rows.append(ids)
rng = random.Random(28)
rng.shuffle(rows)
rows = sorted(rows[:SCAN], key=len)
band = lambda a: next((i for i, (x, y) in enumerate(BANDS) if x <= count[a] < y), None)

found = defaultdict(list)
batches = [rows[at : at + 16] for at in range(0, len(rows), 16)]
rng.shuffle(batches)
with torch.no_grad():
    for part in batches:
        short = min(map(len, part))
        ids = torch.tensor([x[:short] for x in part], device=device)
        best = model(ids, use_cache=False).logits[:, 12:].log_softmax(-1).max(-1)
        for row, chances, answers in zip(ids.tolist(), best.values.exp().tolist(), best.indices.tolist()):
            fits = defaultdict(list)
            for p, (c, a) in enumerate(zip(chances, answers)):
                word = tokenizer.decode(a)
                if c < 0.2 or not word.startswith(" ") or band(a) is None:
                    continue
                kind = kind_of_answer(tokenizer.decode(row[: 13 + p]), word)
                kind = "content" if kind in ("name", "other word", "repeat") else kind
                if kind in ("content", "grammar") and len(found[kind, band(a)]) < EACH_BAND:
                    fits[kind, band(a)].append((row[: 13 + p], a, c))
            if fits:  # one per sentence, from the group we have fewest of
                g = min(fits, key=lambda g: len(found[g]))
                found[g].append(rng.choice(fits[g]))
cases = [(kind, *x) for (kind, _), v in found.items() for x in v]
usual = sum(read_parts(old[at : at + 32].to(device))[1].sum(0) for at in range(0, len(old), 32)) / len(old)

lost = [0.0] * len(cases)
by_length = defaultdict(list)
for i, c in enumerate(cases):
    by_length[len(c[1])].append(i)
for some in by_length.values():
    for at in range(0, len(some), 32):
        these = some[at : at + 32]
        held, chance = read(torch.tensor([cases[i][1] for i in these], device=device))
        best = chance.max(-1)
        u = usual.expand(len(these), -1, -1)
        x = torch.stack([(1 - (swap_parts(held, None, u, [], [n]).gather(1, best.indices[:, None])[:, 0] - best.values).exp()).clamp(-1, 1) for n in LATE], 1).mean(1)
        for i, v in zip(these, x.tolist()):
            lost[i] = v
lost = torch.tensor(lost)
kind, common, sure = [c[0] for c in cases], torch.tensor([float(count[c[2]]) for c in cases]).log10(), torch.tensor([c[3] for c in cases])

print(f"{len(cases)} answers from new sentences. Average share of the chance lost (number of answers):")
print(f"{'times in the text':22}" + "".join(f"{f'{a:,} - {b:,}' if b < 10**9 else f'over {a:,}':>18}" for a, b in BANDS))
for k in ("content", "grammar"):
    line = f"{k:22}"
    for a, b in BANDS:
        me = torch.tensor([x == k for x in kind]) & (common >= torch.tensor(float(a)).log10()) & (common < torch.tensor(float(b)).log10())
        line += f"{f'{lost[me].mean():.0%} ({me.sum()})' if me.any() else '-':>18}"
    print(line)


def compare(title, one, two, fits):
    a, b = (torch.tensor([i for i, k in enumerate(kind) if k == x]) for x in (one, two))
    away = (sure[a][:, None] - sure[b]).abs()
    ok = (away <= 0.10) & fits(common[a][:, None], common[b])
    taken, pairs = set(), []
    for _, i, j in sorted((away[i, j].item(), a[i].item(), b[j].item()) for i, j in ok.nonzero().tolist()):
        if i not in taken and j not in taken:
            taken |= {i, j}
            pairs.append((i, j))
    i, j = torch.tensor(pairs).T
    gap = lost[i] - lost[j]
    g = torch.Generator().manual_seed(0)
    margin = gap[torch.randint(len(gap), (2000, len(gap)), generator=g)].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
    luck = (((torch.randint(0, 2, (1000, len(gap)), generator=g) * 2 - 1) * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()
    print(f"{title:38}{len(pairs):5} pairs  {lost[i].mean():4.0%} / {lost[j].mean():4.0%}  {100 * gap.mean():+5.1f} points (95% margin {100 * margin[0]:+.0f} to {100 * margin[1]:+.0f}), shuffled {luck:.1%}, sure {sure[i].mean():.0%} / {sure[j].mean():.0%}")
    return gap.mean().item(), margin, luck


print()
gap, margin, _ = compare("1. content / grammar, equally common", "content", "grammar", lambda a, b: (a - b).abs() <= torch.tensor(1.5).log10())
c = compare("2. rare / common, content", "content", "content", lambda a, b: b - a >= 1)
g = compare("   rare / common, grammar words", "grammar", "grammar", lambda a, b: b - a >= 1)
print("-> 1: " + ("being content plays no large part" if -0.1 < margin[0] and margin[1] < 0.1 else "content matters" if gap >= 0.1 else "unclear"))
print("-> 2: " + ("rarity matters, within both" if c[0] >= 0.1 and g[0] > 0 and g[2] < 0.01 else "rarity NOT confirmed"))
