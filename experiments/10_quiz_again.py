"""The blind quiz again, with the fix from 09.

Same rules as 08, with these changes, all decided before the first run:
  - every token counts equally
  - 16 ingredients instead of 64
  - 10 real and 10 fake ingredients in the quiz, and freshly drawn sentences

The bar: real ingredients must beat the fakes, by so much that shuffling the
real/fake labels gives a gap this big less than 5% of the time.

Run from the project folder:
    .venv/Scripts/python.exe experiments/10_quiz_again.py solve
    .venv/Scripts/python.exe experiments/10_quiz_again.py examples
    .venv/Scripts/python.exe experiments/10_quiz_again.py quiz
    .venv/Scripts/python.exe experiments/10_quiz_again.py score 1:abc 2:bdf ...
"""

import importlib
import random
import sys

import torch

first_try = importlib.import_module("08_ordinary_text")

STAGE, INGREDIENTS, SPARSITY, SENTENCES, EACH, SEED = 6, 16, 0.05, 3000, 10, 1
SAVED = first_try.SAVES / "quiz_again.pt"


def do_solve():
    from equations import amounts, solve
    from lab import device, record_stage

    rng = random.Random(SEED)
    everything = first_try.sentences()
    articles = sorted({a for a, _ in everything})
    rng.shuffle(articles)
    half = set(articles[: len(articles) // 2])
    old = rng.sample([s for s in everything if s[0] in half], SENTENCES)
    new = rng.sample([s for s in everything if s[0] not in half], SENTENCES)
    x, y = (record_stage([t for _, t in rows], STAGE, equal=True) for rows in (old, new))
    mid = x.mean(0)
    size = (x - mid).norm(dim=-1).mean()
    x, y = (x - mid) / size, (y - mid) / size
    gen = torch.Generator(device).manual_seed(SEED)
    mixed = x.gather(0, torch.rand(x.shape, device=device, generator=gen).argsort(0))

    saved = dict(old=old, new=new, items=[])
    print(f"{'':12}{'rebuilt (new text)':>20}{'per sentence':>14}{'found again':>13}{'in use':>9}")
    for name, data in [("real", x), ("scrambled", mixed)]:
        parts, _, error = solve(data, INGREDIENTS, SPARSITY, rounds=100, starts=2)
        best = error.argmin().item()
        a, b = amounts(x, parts[best][None], SPARSITY)[0], amounts(y, parts[best][None], SPARSITY)[0]
        rebuilt = 1 - ((y - b @ parts[best]) ** 2).sum() / (y**2).sum()
        again = ((parts[best] @ parts[1 - best].T).amax(1) > 0.9).float().mean()
        used = ((a > 0).float().mean(0) > 0.01) & ((b > 0).float().mean(0) > 0.01)
        print(f"{name:12}{rebuilt:20.0%}{(b > 0).sum(1).float().mean():14.1f}{again:13.0%}{used.sum():9}")
        saved[name] = dict(parts=parts[best].cpu(), old=a.cpu(), new=b.cpu())
        saved["items"] += [(name, i) for i in rng.sample(used.nonzero()[:, 0].tolist(), EACH)]
    rng.shuffle(saved["items"])
    torch.save(saved, SAVED)


def do_score(s, answers):
    given = dict(a.split(":") for a in answers)
    assert len(given) == 2 * EACH and all(len(set(v)) == 3 for v in given.values()), "3 letters for each"
    right, real = [], []
    for n, kind, i, rows in first_try.quiz(s):
        right.append(sum(rows["abcdef".index(c)][1] for c in given[str(n)]))
        real.append(kind == "real")
        print(f"#{n:<3} {kind:10} ingredient {i:2}: {right[-1]} of 3")
    gap = lambda flags: sum(r if f else -r for r, f in zip(right, flags))
    rng = random.Random(0)
    shuffled = [gap(rng.sample(real, len(real))) for _ in range(20000)]
    luck = sum(g >= gap(real) for g in shuffled) / len(shuffled)
    for name, flag in [("real", True), ("scrambled", False)]:
        total = sum(r for r, f in zip(right, real) if f == flag)
        print(f"{name:10} {total} of {3 * EACH} = {total / (3 * EACH):.0%}   (guessing = 50%)")
    print(f"Luck gives a gap this big {luck:.1%} of the time. The bar was under 5%: {'PASSED' if luck < 0.05 else 'NOT PASSED'}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "solve":
        do_solve()
    elif step == "examples":
        first_try.do_examples(torch.load(SAVED))
    elif step == "quiz":
        first_try.do_quiz(torch.load(SAVED))
    elif step == "score":
        do_score(torch.load(SAVED), sys.argv[2:])
    else:
        print(__doc__)
