"""Fingerprints of answers: can we estimate them quickly? (No, see below.)

In 21 our own kinds of answers (names, numbers, grammar words ...) mostly did not
differ in timing. Here every answer gets a fingerprint: for each of the 360
parts, an estimate of how much it helped the answer at the last word. Similar
fingerprints form a group. The computer never sees the words or our kinds.

3000 Wikipedia sentences, cut after 24 pieces, in three sets with different
articles: two to find groups, one to judge. Fingerprints are scaled to the same
length, so that only the pattern counts and not how strong it is.

Rule, fixed before running: the estimate is usable if its correlation with
really removing parts is >= 0.7. It was NOT (0.26). So no groups were made from
it: 24 does that by really removing every part.

Run from the project folder (measuring takes some minutes, "report" re-reads it):
    .venv/Scripts/python.exe experiments/23_quick_fingerprints.py [report]
"""

import importlib
import random
import sys
import time

import torch

from fingerprint import fingerprints
from lab import STAGES, device, read, tokenizer
from parts import HEADS, read_parts, swap_parts

o = importlib.import_module("21_ordinary_sentences")
EACH, BATCH, CHECKED = 1000, 32, 24
SAVED = o.SAVED.with_name("fingerprints_estimate.pt")
PARTS = [(n, h) for n in range(STAGES) for h in [*range(HEADS), "thinker"]]
name = lambda p: f"thinker {p[0]}" if p[1] == "thinker" else f"looker {p[0]}.{p[1]}"


def choose():
    """Three sets of new sentences, no article in two sets."""
    everything = importlib.import_module("08_ordinary_text").sentences()
    used = {tuple(ids) for _, ids in torch.load(o.SAVED, weights_only=False)["rows"]}
    random.Random(23).shuffle(everything)
    sets = [[], [], []]
    waiting = [[], [], []]
    for article, text in everything:
        k = article % 3
        if len(sets[k]) >= EACH or "<unk>" in text:
            continue
        ids = tokenizer(text).input_ids
        if len(ids) <= o.LENGTH or tuple(ids[: o.LENGTH]) in used:
            continue
        waiting[k].append(ids[: o.LENGTH])
        if len(waiting[k]) == 64:
            chance = read(torch.tensor(waiting[k], device=device))[1].max(-1).values.exp()
            sets[k] += [x for x, c in zip(waiting[k], chance.tolist()) if c >= o.LEAST]
            waiting[k] = []
        if all(len(s) >= EACH for s in sets):
            break
    return torch.tensor(sum((s[:EACH] for s in sets), []), device=device), [min(len(s), EACH) for s in sets]


def measure():
    start = time.time()
    ids, sizes = choose()
    looks = thoughts = 0
    for at in range(0, len(ids), BATCH):
        a, b = read_parts(ids[at : at + BATCH])
        looks, thoughts = looks + a.sum(0) / len(ids), thoughts + b.sum(0) / len(ids)
    rows = [fingerprints(ids[at : at + BATCH], looks, thoughts) for at in range(0, len(ids), BATCH)]
    x, answer, chance = (torch.cat([r[i] for r in rows]) for i in range(3))
    print(f"{len(ids)} sentences {sizes}, fingerprints after {time.time() - start:.0f} s.", flush=True)

    some = torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))[:CHECKED].to(device)
    held, before = read(ids[some])
    pick = lambda c: c.gather(1, answer[some, None])[:, 0]
    usual_looks, usual_thoughts = looks.expand(CHECKED, -1, -1, -1), thoughts.expand(CHECKED, -1, -1)
    real = torch.stack([pick(before) - pick(swap_parts(held, usual_looks, usual_thoughts, [] if h == "thinker" else [(n, h)], [n] if h == "thinker" else []))
                        for n, h in PARTS], 1)
    torch.save(dict(ids=ids.cpu(), x=x.cpu(), answer=answer.cpu(), chance=chance.cpu(), some=some.cpu(), real=real.cpu()), SAVED)
    print(f"Saved after {time.time() - start:.0f} s.", flush=True)


def check_estimate():
    s = torch.load(SAVED, weights_only=False)
    guess, real = s["x"][s["some"]], s["real"]
    cor = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
    thinker = torch.tensor([p[1] == "thinker" for p in PARTS])
    early = torch.tensor([p[0] < 12 for p in PARTS])
    each = [cor(a, b) for a, b in zip(guess, real)]
    print(f"\n0. Estimate against really removing ({CHECKED} sentences x {len(PARTS)} parts): correlation {cor(guess, real):.2f} -> {'usable' if cor(guess, real) >= 0.7 else 'NOT usable'}")
    print(f"   lookers {cor(guess[:, ~thinker], real[:, ~thinker]):.2f}, thinkers {cor(guess[:, thinker], real[:, thinker]):.2f}, "
          f"layers 0-11 {cor(guess[:, early], real[:, early]):.2f}, layers 12-23 {cor(guess[:, ~early], real[:, ~early]):.2f}, "
          f"per sentence: middle {sorted(each)[len(each) // 2]:.2f}, lowest {min(each):.2f}")


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    check_estimate()
