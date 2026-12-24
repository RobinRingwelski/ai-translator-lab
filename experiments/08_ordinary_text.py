"""Does the maths find anything we can name in text we did not choose?

Text: WikiText-2, ordinary Wikipedia articles. Half of the articles are used to
solve for ingredients, the other half only for testing.

The blind quiz, so we cannot fool ourselves with nice names:
  1. "examples": for 18 ingredients, show the sentences that contain most of it.
     12 are real, picked at random from all we found. 6 are fake: solved from
     scrambled numbers. Nobody is told which. Write down a name for each.
  2. "quiz": for each, 6 sentences from OTHER articles. 3 contain a lot of the
     ingredient, 3 contain none. Use only the name to pick the 3.
  3. "score": compare the answers. Guessing gets half of them right.

Settings were fixed before the first run: stage 6, 64 ingredients, sparsity 0.05.

Run from the project folder:
    .venv/Scripts/python.exe experiments/08_ordinary_text.py solve
    .venv/Scripts/python.exe experiments/08_ordinary_text.py examples
    .venv/Scripts/python.exe experiments/08_ordinary_text.py quiz
    .venv/Scripts/python.exe experiments/08_ordinary_text.py score 1:abc 2:bdf ...
"""

import random
import re
import sys
from pathlib import Path

import torch

from which_model import SAVES

STAGE, INGREDIENTS, SPARSITY, SENTENCES = 6, 64, 0.05, 3000
REAL, FAKE = 12, 6
DATA = Path(__file__).resolve().parent.parent / "data"
SAVED = SAVES / "ordinary_text.pt"
sys.stdout.reconfigure(encoding="utf-8")


def sentences():
    """Sentences of 12 to 30 words, each with the number of its article."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    file = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
                           repo_type="dataset", local_dir=DATA / "wikitext")
    article, out = -1, []
    for line in pq.read_table(file)["text"].to_pylist():
        line = line.strip()
        if re.fullmatch(r"= [^=].*[^=] =", line):
            article += 1
        if not line or line.startswith("="):
            continue
        # The file has odd spacing around punctuation. Put it back to normal.
        line = re.sub(r" @(.)@ ", r"\1", line)
        line = re.sub(r" ([.,;:!?)\]%]|'s\b|n't\b)", r"\1", line).replace("( ", "(")
        line = re.sub(r'" ([^"]*?) "', r'"\1"', line)
        out += [(article, s) for s in re.split(r"(?<=[a-z0-9)][.!?]) (?=[A-Z])", line) if 12 <= len(s.split()) <= 30]
    return out


def do_solve():
    from equations import amounts, solve
    from lab import device, record_stage

    rng = random.Random(0)
    everything = sentences()
    articles = sorted({a for a, _ in everything})
    rng.shuffle(articles)
    first = set(articles[: len(articles) // 2])
    old = rng.sample([s for s in everything if s[0] in first], SENTENCES)
    new = rng.sample([s for s in everything if s[0] not in first], SENTENCES)
    print(f"{len(articles)} articles, {len(everything):,} sentences. Using {SENTENCES} to solve and {SENTENCES} from other articles to test.")

    x, y = (record_stage([t for _, t in rows], STAGE) for rows in (old, new))
    mid = x.mean(0)
    size = (x - mid).norm(dim=-1).mean()
    x, y = (x - mid) / size, (y - mid) / size
    gen = torch.Generator(device).manual_seed(1)
    mixed = x.gather(0, torch.rand(x.shape, device=device, generator=gen).argsort(0))

    saved = dict(old=old, new=new)
    print(f"\n{'':12}{'rebuilt (new text)':>20}{'per sentence':>14}{'found again':>13}")
    for name, data in [("real", x), ("scrambled", mixed)]:
        parts, _, error = solve(data, INGREDIENTS, SPARSITY, starts=2)
        best = error.argmin().item()
        a, b = amounts(x, parts[best][None], SPARSITY)[0], amounts(y, parts[best][None], SPARSITY)[0]
        rebuilt = 1 - ((y - b @ parts[best]) ** 2).sum() / (y**2).sum()
        # Does a second random start end up with the same ingredients?
        again = ((parts[best] @ parts[1 - best].T).amax(1) > 0.9).float().mean()
        print(f"{name:12}{rebuilt:20.0%}{(b > 0).sum(1).float().mean():14.1f}{again:13.0%}")
        saved[name] = dict(parts=parts[best].cpu(), old=a.cpu(), new=b.cpu())
    saved["size"] = size.item()

    # Choose what goes in the quiz, at random among ingredients that are used
    # by at least 1% of the sentences in both halves. The order is secret.
    items = []
    for name, count in [("real", REAL), ("scrambled", FAKE)]:
        used = ((saved[name]["old"] > 0).float().mean(0) > 0.01) & ((saved[name]["new"] > 0).float().mean(0) > 0.01)
        print(f"{name}: {used.sum()} of {INGREDIENTS} ingredients are in use")
        items += [(name, i) for i in rng.sample(used.nonzero()[:, 0].tolist(), count)]
    rng.shuffle(items)
    saved["items"] = items
    torch.save(saved, SAVED)


def top(rows, amount, count, rng=None, pool=None):
    """Sentences with most of the ingredient, at most one per article."""
    seen, out = set(), []
    for i in amount.argsort(descending=True).tolist():
        if rows[i][0] not in seen:
            seen.add(rows[i][0])
            out.append(rows[i][1])
        if len(out) == (pool or count):
            break
    return rng.sample(out, count) if rng else out


def do_examples(s):
    for n, (kind, i) in enumerate(s["items"], 1):
        print(f"\n#{n}")
        for t in top(s["old"], s[kind]["old"][:, i], 7):
            print(f"  - {t}")


def quiz(s):
    rng = random.Random(7)
    for n, (kind, i) in enumerate(s["items"], 1):
        amount = s[kind]["new"][:, i]
        many = top(s["new"], amount, 3, rng, pool=20)
        none = rng.sample([s["new"][j][1] for j in (amount == 0).nonzero()[:, 0].tolist()], 3)
        rows = [(t, True) for t in many] + [(t, False) for t in none]
        rng.shuffle(rows)
        yield n, kind, i, rows


def do_quiz(s):
    for n, _, _, rows in quiz(s):
        print(f"\n#{n}")
        for letter, (t, _) in zip("abcdef", rows):
            print(f"  {letter}) {t}")


def do_score(s, answers):
    given = dict(a.split(":") for a in answers)
    assert len(given) == REAL + FAKE and all(len(set(v)) == 3 for v in given.values()), "3 letters for each"
    total = {"real": [], "scrambled": []}
    for n, kind, i, rows in quiz(s):
        right = sum(rows["abcdef".index(c)][1] for c in given[str(n)])
        total[kind].append(right)
        print(f"#{n:<3} {kind:10} ingredient {i:2}: {right} of 3")
    for kind, r in total.items():
        print(f"{kind:10} {sum(r)} of {3 * len(r)} = {sum(r) / (3 * len(r)):.0%}   (guessing = 50%)")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "solve":
        do_solve()
    elif step in ("examples", "quiz", "score"):
        s = torch.load(SAVED)
        {"examples": do_examples, "quiz": do_quiz}[step](s) if step != "score" else do_score(s, sys.argv[2:])
    else:
        print(__doc__)
