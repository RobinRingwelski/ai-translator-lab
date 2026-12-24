"""Does 28 ("rare words rely more on thinkers 19 to 22") survive what 30 found?

28 replaced a thinker by its average. 30 shows that this average pushes towards
common words, so it may hurt rare answers by itself. Same test, other fillings.
Rule, fixed before running: pairs about equally sure (within 10 points), one
answer at least 10 times as common as the other. Rare must lose >= 10 points
more, shuffled < 1%, with BOTH the fair average and nothing.
"Lost" is the average over switching off 19, 20, 21 or 22 alone, as in 28.
The 2000 sentences of 29. Averages from the 3000 of 24.

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/31_is_rare_still_true.py
"""

import importlib
from collections import defaultdict

import torch

from lab import device, read
from parts import read_parts, swap_parts

e = importlib.import_module("29_fall_back_to_common")
LATE = [19, 20, 21, 22]
saved = torch.load(e.m.SAVED, weights_only=False)
by_length, log_common = e.new_sentences(saved["ids"])
how_common = log_common.cpu()[saved["answer"]]


def average(rows):
    ids = saved["ids"][rows].to(device)
    return sum(read_parts(ids[at : at + 32])[1].sum(0) for at in range(0, len(ids), 32)) / len(ids)


of_rare, of_common = average(how_common <= 3), average(how_common > 4)
fill = {"common average": of_common, "fair average": (of_rare + of_common) / 2, "rare average": of_rare, "nothing": torch.zeros_like(of_rare)}
out = defaultdict(list)
for some in by_length.values():
    for at in range(0, len(some), 32):
        ids = torch.tensor(some[at : at + 32], device=device)
        held, chance = read(ids)
        top = chance.max(-1)
        out["sure"].append(top.values.exp().cpu())
        out["common"].append(log_common[top.indices].cpu())
        for f, usual in fill.items():
            u = usual.expand(len(ids), -1, -1)
            out[f].append(torch.stack([(1 - (swap_parts(held, None, u, [], [n]).gather(1, top.indices[:, None])[:, 0] - top.values).exp()).clamp(-1, 1) for n in LATE], 1).cpu())
s = {k: torch.cat(v) for k, v in out.items()}
sure, common = s["sure"], s["common"]

away = (sure[:, None] - sure).abs()
i, j = ((away <= 0.10) & (common - common[:, None] >= 1)).nonzero().T  # i rare, j common
taken, pairs = set(), []
for k in away[i, j].argsort(stable=True).tolist():
    x, y = i[k].item(), j[k].item()
    if x not in taken and y not in taken:
        taken |= {x, y}
        pairs.append((x, y))
a, b = torch.tensor(pairs).T
print(f"{len(pairs)} pairs, times in the text {10 ** common[a].median():,.0f} / {10 ** common[b].median():,.0f}, sure {sure[a].mean():.0%} / {sure[b].mean():.0%}")
print(f"{'replaced by':16}{'rare':>6}{'common':>8}{'difference':>12}   per thinker")
ok = {}
for f in fill:
    gap = (s[f][a] - s[f][b]).mean(1)
    flips = torch.randint(0, 2, (1000, len(gap)), generator=torch.Generator().manual_seed(0)) * 2 - 1
    luck = ((flips * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()
    ok[f] = gap.mean().item() >= 0.10 and luck < 0.01
    print(f"{f:16}{s[f][a].mean():6.0%}{s[f][b].mean():8.0%}{100 * gap.mean():+8.1f} pts   " + ", ".join(f"{n}: {100 * d:+.0f}" for n, d in zip(LATE, (s[f][a] - s[f][b]).mean(0).tolist())) + f"   shuffled {luck:.1%}")
print("-> 28 " + ("still HOLDS" if ok["fair average"] and ok["nothing"] else "does NOT hold with both"))
