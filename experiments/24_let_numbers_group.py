"""Do answers fall into groups by HOW they were made? The numbers decide, not we.

In 21 our own kinds of answers (names, numbers, grammar words ...) mostly did not
differ in timing. Here every answer gets a fingerprint: for each of the 360
parts, the share of the answer's chance that is lost when that part does its
usual (average) thing at the last word. Similar fingerprints form a group. The
computer never sees the words or our kinds.

The 3000 sentences of 23, in three sets with different articles: two to find
groups, one to judge. Fingerprints are scaled to the same length, so that only
the pattern counts and not how strong it is.

Rules, fixed before 23 was run:
  1. The groups can be found again: sets 1 and 2 lead to the same grouping of
     set 3, agreement >= 0.7 (0 = luck, 1 = the same), average over 5 tries.
     2 to 10 groups are tried; the largest number that passes 1 and 2 is used.
  2. They are clumps, not slices of an even cloud: they fit set 3 better than in
     all 20 fake clouds with the same overall shape (same averages, spreads and
     correlations between parts).
  3. They mean something: they go together with our kinds, which they never saw.
     Shuffled groups do that as strongly in < 1% of 1000 tries.
Changed after 23, before seeing any groups: parts are really removed instead of
estimated, and the loss is a share of the chance (from -1 to 1).

Run from the project folder (measuring takes some minutes, "report" re-reads it):
    .venv/Scripts/python.exe experiments/24_let_numbers_group.py [report]
"""

import importlib
import sys
import time
from collections import Counter

import torch

from blank import kind_of_answer
from fingerprint import agreement, group, nearest, remove_each_part
from lab import device, tokenizer
from parts import read_parts

quick = importlib.import_module("23_quick_fingerprints")
EACH, PARTS, name = quick.EACH, quick.PARTS, quick.name
SAVED = quick.SAVED.with_name("fingerprints.pt")


def measure():
    start = time.time()
    ids = torch.load(quick.SAVED, weights_only=False)["ids"].to(device)
    looks = thoughts = 0
    for at in range(0, len(ids), 32):
        a, b = read_parts(ids[at : at + 32])
        looks, thoughts = looks + a.sum(0) / len(ids), thoughts + b.sum(0) / len(ids)
    rows = [[t.cpu() for t in remove_each_part(ids[at : at + 32], looks, thoughts)] for at in range(0, len(ids), 32)]
    drop, answer, chance = (torch.cat([r[i] for r in rows]) for i in range(3))
    torch.save(dict(ids=ids.cpu(), drop=drop, answer=answer, chance=chance), SAVED)
    print(f"{len(ids)} sentences, every part removed in {time.time() - start:.0f} s.", flush=True)


def shared(a, b):
    """How much knowing one sorting tells about the other (mutual information, in bits)."""
    table = torch.zeros(int(a.max()) + 1, int(b.max()) + 1, dtype=torch.double).index_put_((a, b), torch.ones(len(a), dtype=torch.double), accumulate=True)
    q = table / table.sum()
    luck = q.sum(1, keepdim=True) @ q.sum(0, keepdim=True)
    return (q * (q / luck).clamp(min=1e-300).log2()).sum().item()


def groups():
    s = torch.load(SAVED, weights_only=False)
    x = (1 - (-s["drop"]).exp()).clamp(-1, 1)  # share of the chance that is lost
    x = x / x.norm(dim=1, keepdim=True)
    one, two, three = x[:EACH], x[EACH : 2 * EACH], x[2 * EACH :]
    fits = lambda c, y: 1 - ((torch.cdist(y, c).amin(1) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()).item()

    print("\n1. and 2. Can the groups be found again, and are they clumps?")
    middle, spread = x.mean(0), torch.linalg.cholesky(torch.cov(x.T).double() + 1e-9 * torch.eye(x.shape[1])).float()
    g = torch.Generator().manual_seed(0)
    fakes = []
    for _ in range(20):
        f = middle + torch.randn(2 * EACH, x.shape[1], generator=g) @ spread.T
        fakes.append(f / f.norm(dim=1, keepdim=True))
    print(f"   {'groups':>8}{'found again':>13}{'fit, real':>11}{'fit, 20 fakes':>18}")
    passed = []
    for k in range(2, 11):
        again = sum(agreement(nearest(three, group(one, k, seed=i)), nearest(three, group(two, k, seed=50 + i))) for i in range(5)) / 5
        real = fits(group(one, k), three)
        fake = [fits(group(f[:EACH], k, starts=3), f[EACH:]) for f in fakes]
        clumps = real > max(fake)
        passed += [k] if again >= 0.7 and clumps else []
        print(f"   {k:8}{again:13.2f}{real:11.1%}{min(fake):11.1%} -{max(fake):6.1%}   {'found again' if again >= 0.7 else ''}{', clumps' if clumps else ''}", flush=True)
    print(f"   Passing both: {passed or 'none'}")

    k = max(passed) if passed else 4
    if not passed:
        print(f"   No number of groups passes. Below, {k} groups, only to look at.")
    centres = group(torch.cat([one, two]), k)
    mine = nearest(three, centres)
    texts, answers = [tokenizer.decode(i) for i in s["ids"][2 * EACH :].tolist()], [tokenizer.decode(a) for a in s["answer"][2 * EACH :].tolist()]
    kinds = [kind_of_answer(t, a) for t, a in zip(texts, answers)]
    names = sorted(set(kinds))
    label = torch.tensor([names.index(x) for x in kinds])
    real = shared(mine, label)
    luck = [shared(mine[torch.randperm(EACH, generator=torch.Generator().manual_seed(i))], label) for i in range(1000)]
    print(f"\n3. Groups and our kinds, set 3: {real:.2f} bits shared, shuffled at most {max(luck):.2f} -> "
          f"{'they go together' if sum(v >= real for v in luck) < 10 else 'no relation shown'}   (agreement {agreement(mine, label):.2f}: 1 would be the same sorting)")
    print("\n   The groups, set 3")
    for j in torch.bincount(mine, minlength=k).argsort(descending=True).tolist():
        me = (mine == j).nonzero()[:, 0].tolist()
        often = lambda items, n: ", ".join(f"{w!r} {c / len(me):.0%}" if w.strip() != w or len(w) < 3 else f"{w} {c / len(me):.0%}" for w, c in Counter(items).most_common(n))
        apart = centres[j] - x[: 2 * EACH].mean(0)
        print(f"\n   Group {j + 1}: {len(me)} answers, certainty {s['chance'][2 * EACH :][me].exp().median():.0%}")
        print(f"     kinds:    {often([kinds[i] for i in me], 4)}")
        print(f"     answers:  {often([answers[i] for i in me], 8)}")
        print("     parts, more than usual: " + ", ".join(f"{name(PARTS[i])} {apart[i]:+.2f}" for i in apart.argsort(descending=True)[:5].tolist()))
        print("     parts, less than usual: " + ", ".join(f"{name(PARTS[i])} {apart[i]:+.2f}" for i in apart.argsort()[:3].tolist()))


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    groups()
