"""Are the groups of 24 real, and is there something we can say with them?

24 passed its rules, but nearly every group was about thinkers 0 and 23. Written
after seeing 24, with rules fixed before running this:
  1. Tougher fakes. Those of 24 had the right averages and correlations, but a
     smooth spread for every part. A part that is all-or-nothing beats that
     without any clumps. New fakes copy the real values of every single part AND
     how parts go together in pairs. Real must fit better than all 20.
  2. Without thinkers 0 and 23: groups found again >= 0.7?
  3. From group 3 of 24: answers with content (names, other words, rest of a
     word, repeats) rely more on thinkers 19 to 22 than grammar words and signs.
     Tested on sets 1 and 2, which we did not look at in this way. Every content
     answer is paired with one of grammar or sign that the model was equally sure
     of (within 5 points). The average share of chance lost must differ by
     >= 10 points in both sets, and shuffled in < 1% of 1000 tries.

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/25_doubt_the_groups.py
"""

import importlib

import torch

from blank import kind_of_answer
from fingerprint import agreement, group, nearest
from lab import tokenizer

m = importlib.import_module("24_let_numbers_group")
s = torch.load(m.SAVED, weights_only=False)
EACH, PARTS = m.EACH, m.PARTS
raw = (1 - (-s["drop"]).exp()).clamp(-1, 1)
unit = lambda x: x / x.norm(dim=1, keepdim=True)
fits = lambda c, y: 1 - ((torch.cdist(y, c).amin(1) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()).item()
x = unit(raw)

v = ((raw - raw.mean(0)) ** 2).sum(0)
print("Loudest parts (share of all differences between answers): " + ", ".join(f"{m.name(PARTS[i])} {v[i] / v.sum():.0%}" for i in v.argsort(descending=True)[:8].tolist()))

print("\n1. Tougher fakes")
normal = torch.distributions.Normal(0.0, 1.0)
n = len(raw)
g = torch.Generator().manual_seed(1)
rank = (raw + 1e-7 * torch.rand(raw.shape, generator=g)).argsort(0).argsort(0)
smooth = normal.icdf((rank + 0.5) / n)
spread = torch.linalg.cholesky(torch.corrcoef(smooth.T).double() + 1e-6 * torch.eye(raw.shape[1])).float()
ordered = raw.sort(0).values
fakes = []
for _ in range(20):
    z = torch.randn(2 * EACH, raw.shape[1], generator=g) @ spread.T
    fakes.append(unit(ordered.gather(0, (normal.cdf(z / spread.norm(dim=1)) * n).long().clamp(0, n - 1))))
for k in (2, 3, 5, 6):
    real = fits(group(x[:EACH], k), x[2 * EACH :])
    fake = [fits(group(f[:EACH], k, starts=3), f[EACH:]) for f in fakes]
    print(f"   {k} groups: real {real:.1%}, fakes {min(fake):.1%} - {max(fake):.1%} -> {'clumps' if real > max(fake) else 'NOT better than the fakes'}", flush=True)

print("\n2. Without thinkers 0 and 23")
keep = [i for i, p in enumerate(PARTS) if p not in ((0, "thinker"), (23, "thinker"))]
y = unit(raw[:, keep])
for k in range(2, 11):
    pairs = [(nearest(y[2 * EACH :], group(y[:EACH], k, seed=i)), nearest(y[2 * EACH :], group(y[EACH : 2 * EACH], k, seed=50 + i))) for i in range(3)]
    again = sum(agreement(a, b) for a, b in pairs) / 3
    old = nearest(x[2 * EACH :], group(x[: 2 * EACH], k))
    print(f"   {k:2} groups: found again {again:.2f}{' yes' if again >= 0.7 else ''}   (the same groups as in 24: {agreement(pairs[0][0], old):.2f})", flush=True)

print("\n3. Content relies on thinkers 19 to 22")
kinds = [kind_of_answer(tokenizer.decode(i), tokenizer.decode(a)) for i, a in zip(s["ids"].tolist(), s["answer"].tolist())]
late = [PARTS.index((n, "thinker")) for n in range(19, 23)]
lost, sure = raw[:, late].mean(1), s["chance"].exp()
for title, rows in (("set 1", range(EACH)), ("set 2", range(EACH, 2 * EACH))):
    content = [i for i in rows if kinds[i] in ("name", "other word", "rest of a word", "repeat")]
    other = [i for i in rows if kinds[i] in ("grammar", "other sign")]
    pairs = []
    for i in content:
        j = min(other, key=lambda j: abs(sure[i] - sure[j]), default=None)
        if j is not None and abs(sure[i] - sure[j]) <= 0.05:
            pairs.append((i, j))
            other.remove(j)
    a, b = lost[[i for i, _ in pairs]], lost[[j for _, j in pairs]]
    gap = (a - b).mean().item()
    flips = torch.randint(0, 2, (1000, len(pairs)), generator=torch.Generator().manual_seed(0)) * 2 - 1
    luck = ((flips * (a - b)).mean(1) >= gap).float().mean().item()
    print(f"   {title}, {len(pairs)} pairs: content loses {a.mean():.0%}, grammar and signs {b.mean():.0%}, difference {100 * gap:.0f} points, shuffled {luck:.1%} -> {'HOLDS' if gap >= 0.1 and luck < 0.01 else 'does not hold'}")
    for t in range(4):
        p = raw[:, late[t]]
        print(f"      thinker {19 + t}: {p[[i for i, _ in pairs]].mean():.0%} against {p[[j for _, j in pairs]].mean():.0%}")
