"""Do content words rely on thinkers 19 to 22 because they are content, or because they are rare?

25 and 26: content answers lose about 30% of their chance without one of these
thinkers, grammar words and signs about 2%. But content is also rarer. How
common a piece is: how often it occurs in all our Wikipedia sentences.

Uses the 3000 answers measured in 24. Pairs are always about equally sure
(within 10 points). Rules, fixed before running, a difference counts if it is
>= 10 points of chance lost and shuffled pairs reach it in < 1% of 1000 tries:
  1. same rarity, other kind: content against grammar and signs, counts within
     a factor 1.5 of each other.
  2. same kind, other rarity: content, at least 10 times as common.
  only 1 -> content. only 2 -> rarity. both -> both play a part. At least 60
  pairs are needed for each.
Also shown: whole content words against grammar words only (no parts of words,
no signs), and the same comparisons within grammar.

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/27_content_or_rare.py
"""

import importlib
from collections import Counter

import torch

from blank import kind_of_answer
from lab import tokenizer

m = importlib.import_module("24_let_numbers_group")
s = torch.load(m.SAVED, weights_only=False)
late = [m.PARTS.index((n, "thinker")) for n in range(19, 23)]
lost = (1 - (-s["drop"][:, late]).exp()).clamp(-1, 1).mean(1)
sure, answer = s["chance"].exp(), s["answer"].tolist()
kinds = [kind_of_answer(tokenizer.decode(i), tokenizer.decode(a)) for i, a in zip(s["ids"].tolist(), answer)]
count = Counter()
texts = [t for _, t in importlib.import_module("08_ordinary_text").sentences()]
for at in range(0, len(texts), 1000):
    for ids in tokenizer(texts[at : at + 1000]).input_ids:
        count.update(ids)
common = torch.tensor([count[a] + 1.0 for a in answer]).log10()
print(f"{sum(count.values()):,} pieces counted in {len(texts):,} sentences.")

WORDS, CONTENT = ("name", "other word", "repeat"), ("name", "other word", "repeat", "rest of a word")
print(f"\n{'':18}{'answers':>8}{'times in the text, median':>27}{'middle half':>20}{'chance lost':>13}")
for k in sorted(set(kinds)):
    me = torch.tensor([x == k for x in kinds])
    q = 10 ** common[me].quantile(torch.tensor([0.25, 0.5, 0.75]))
    print(f"{k:18}{me.sum():8}{q[1]:27,.0f}{f'{q[0]:,.0f} - {q[2]:,.0f}':>20}{lost[me].mean():13.0%}")


def match(one, two, fits):
    """Pairs that are about equally sure and fit, the closest first, every answer used once."""
    a, b = (torch.tensor([i for i, k in enumerate(kinds) if k in some]) for some in (one, two))
    away = (sure[a][:, None] - sure[b]).abs()
    ok = (away <= 0.10) & fits(common[a][:, None], common[b])
    if one == two:
        ok &= a[:, None] != b
    options = sorted((away[i, j].item(), a[i].item(), b[j].item()) for i, j in ok.nonzero().tolist())
    used, pairs = set(), []
    for _, i, j in options:
        if i not in used and j not in used:
            used |= {i, j}
            pairs.append((i, j))
    return torch.tensor(pairs).view(-1, 2)


def judge(title, pairs):
    if len(pairs) < 60:
        print(f"{title:52} only {len(pairs)} pairs, too few")
        return None
    i, j = pairs.T
    gap = lost[i] - lost[j]
    flips = torch.randint(0, 2, (1000, len(gap)), generator=torch.Generator().manual_seed(0)) * 2 - 1
    luck = ((flips * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()
    parts = [gap[(i // m.EACH) == n].mean().item() * 100 for n in range(3)]  # by the article set of the first
    print(f"{title:52}{len(pairs):5} pairs  {lost[i].mean():4.0%} / {lost[j].mean():4.0%}  {100 * gap.mean():+5.0f} points, shuffled {luck:5.1%}"
          f"   times in text {10 ** common[i].median():,.0f} / {10 ** common[j].median():,.0f}, sure {sure[i].mean():.0%} / {sure[j].mean():.0%}, per set " + " ".join(f"{p:+.0f}" for p in parts))
    return gap.mean().item() >= 0.10 and luck < 0.01


alike = lambda a, b: (a - b).abs() <= torch.tensor(1.5).log10()
rarer = lambda a, b: b - a >= 1
SMALL = ("grammar", "other sign")
print()
one = judge("1. content / grammar+signs, equally common", match(CONTENT, SMALL, alike))
two = judge("2. rare / common, both content", match(CONTENT, CONTENT, rarer))
if None not in (one, two):
    print("-> " + {(True, False): "CONTENT", (False, True): "RARITY", (True, True): "BOTH play a part", (False, False): "neither shown"}[one, two])
print("\nAlso shown")
judge("whole content words / grammar words, equally common", match(WORDS, ("grammar",), alike))
judge("rare / common, both whole content words", match(WORDS, WORDS, rarer))
judge("rare / common, both grammar words", match(("grammar",), ("grammar",), rarer))
judge("rare / common, both grammar or signs", match(SMALL, SMALL, rarer))
pairs = match(CONTENT, SMALL, alike)
print("\nSome pairs of 1: " + ", ".join(f"{tokenizer.decode(answer[i]).strip()}/{tokenizer.decode(answer[j]).strip()}" for i, j in pairs[:30].tolist()))
