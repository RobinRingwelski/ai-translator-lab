"""29 held, but was it the average we put in?

With "nothing" instead of the average, 29 hardly showed a fall back to common
words. So the average itself may push towards common words. Written after seeing
29, rules fixed before running, same 2000 sentences:

  The four thinkers 19 to 22 now give, at the last word:
    rare average     from sentences whose answer is rare (up to 1000 times in the text)
    common average   from sentences whose answer is common (over 10,000 times)
    fair average     half of each
    nothing          zero
  The averages come from the 3000 sentences of 24, not from the ones judged.
  Each is held to both rules of 29, against the four other groups treated in
  the same way.
  - "Without these thinkers the model leans to common words" holds only if the
    fair average AND nothing pass both rules.
  - "The average push of these thinkers is towards common words" holds if putting
    in the fair average, compared with nothing, moves the whole leaning by
    >= 0.2 (log scale), and by at least twice as much as for any other group.
Also shown: the direct push of these averages, read straight as words.

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/30_or_is_it_the_average.py
"""

import importlib
from collections import defaultdict

import torch

from lab import device, model, read, tokenizer
from parts import read_parts, swap_parts

e = importlib.import_module("29_fall_back_to_common")
GROUPS, LATE, OTHERS = e.GROUPS, e.LATE, e.OTHERS

saved = torch.load(e.m.SAVED, weights_only=False)
by_length, log_common = e.new_sentences(saved["ids"])
how_common = log_common.cpu()[saved["answer"]]


def average(rows):
    ids = saved["ids"][rows].to(device)
    return sum(read_parts(ids[at : at + 32])[1].sum(0) for at in range(0, len(ids), 32)) / len(ids)


of_rare, of_common = average(how_common <= 3), average(how_common > 4)
fill = {"rare": of_rare, "common": of_common, "fair": (of_rare + of_common) / 2, "nothing": torch.zeros_like(of_rare)}
print(f"Averages from {(how_common <= 3).sum()} rare and {(how_common > 4).sum()} common answers.")

out = defaultdict(list)
for some in by_length.values():
    for at in range(0, len(some), 32):
        ids = torch.tensor(some[at : at + 32], device=device)
        held, chance = read(ids)
        top = chance.max(-1)
        out["old"].append(top.indices.cpu())
        out["lean before"].append((chance.exp() @ log_common).cpu())
        for f, usual in fill.items():
            for g, n in GROUPS.items():
                if f in ("rare", "common") and g != LATE:
                    continue
                now = swap_parts(held, None, usual.expand(len(ids), -1, -1), [], n)
                out[(f, g), "new"].append(now.argmax(-1).cpu())
                out[(f, g), "lost"].append((1 - (now.gather(1, top.indices[:, None])[:, 0] - top.values).exp()).clamp(-1, 1).cpu())
                out[(f, g), "lean"].append((now.exp() @ log_common).cpu())
s = {k: torch.cat(v) for k, v in out.items()}
s["common"] = common = log_common.cpu()
old = common[s["old"]]
lean = {v: (s[v, "lean"] - s["lean before"]).mean().item() for v in {k[0] for k in s if isinstance(k, tuple)}}

print(f"\n{'19-22 give':12}{'changed':>8}{'more common':>13}{'leaning':>9}   equal damage, against the other groups")
passes = {}
for f in fill:
    late = (f, LATE)
    ch = s[late, "new"] != s["old"]
    more = (common[s[late, "new"]] > old)[ch].float().mean().item()
    per_case = defaultdict(list)
    for g in OTHERS:
        other = ("nothing" if f == "nothing" else "fair", g)
        for x, y in e.pairs_of(s, other, late):
            per_case[x].append((common[s[late, "new"][x]] - common[s[other, "new"][y]]).item())
    gap = torch.tensor([sum(d) / len(d) for d in per_case.values()])
    g1 = torch.Generator().manual_seed(0)
    luck = (((torch.randint(0, 2, (1000, len(gap)), generator=g1) * 2 - 1) * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()
    margin = gap[torch.randint(len(gap), (2000, len(gap)), generator=g1)].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
    passes[f] = more >= 2 / 3 and gap.mean().item() >= 0.3 and luck < 0.01
    print(f"{f:12}{ch.float().mean():8.0%}{more:13.0%}{lean[late]:+9.2f}   {len(gap)} cases, {10 ** gap.mean():.2f} times as common (95% margin {10 ** margin[0]:.2f} to {10 ** margin[1]:.2f}), shuffled {luck:.1%} -> {'passes' if passes[f] else 'FAILS'}")

print("\nHow the whole leaning moves from nothing to the fair average")
push = {g: lean["fair", g] - lean["nothing", g] for g in GROUPS}
for g in GROUPS:
    print(f"   {g:6} nothing {lean['nothing', g]:+.2f}   fair average {lean['fair', g]:+.2f}   the average moves it {push[g]:+.2f}")
print("-> without them it leans to common words: " + ("HOLDS" if passes["fair"] and passes["nothing"] else "does NOT hold"))
print("-> their average push is towards common words: " + ("HOLDS" if push[LATE] >= 0.2 and push[LATE] >= 2 * max(push[g] for g in OTHERS) else "does NOT hold"))

print("\nRead straight as words, the push of 19-22")
words = model.lm_head.weight.detach()
real = (common > 1).to(device)  # only pieces that occur in our text
for f in ("rare", "common"):
    score = (words @ fill[f][GROUPS[LATE]].sum(0))[real]
    c = log_common[real]
    r = torch.corrcoef(torch.stack([score, c]))[0, 1].item()
    best = real.nonzero()[:, 0][score.topk(12).indices]
    print(f"   {f} average: goes together with how common a word is {r:+.2f}. Most pushed: " + " ".join(repr(tokenizer.decode(i)) for i in best.tolist()))
