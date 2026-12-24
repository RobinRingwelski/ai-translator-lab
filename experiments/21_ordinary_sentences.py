"""Which words decide an answer, and when? Hundreds of ordinary sentences.

11 to 20 were about a few kinds of questions we wrote ourselves, mostly
capitals. Is that picture (few words decide, handed over late to the last word)
how the model works in general?

Wikipedia sentences, cut after 24 pieces. The model's own next piece is "the
answer", right or wrong, if it gives it a chance of at least 20%.
  1. Which words? Blank out one piece at the start (stage 0). It "decides" if
     at least half of the answer's chance is lost. The last piece is left out:
     the answer is read from there, so it nearly always matters.
  2. When? At each stage blank out ALL pieces but the last. The first stage from
     which at least half of the chance is kept is the handover.
A blank is the average of what the model holds at that stage. Check: the
numbers of another sentence instead.

Rules, fixed before running:
  few words decide:   at least half of the answers have 3 or fewer.
  handed over late:   >= 75% at stage 14 or later: general. < 50%: not general.
  kinds of answers work differently: two kinds differ by >= 4 stages (median
     handover) in both halves (different articles), same direction, and shuffled
     kinds do that in < 5% of 1000 tries. Kinds need >= 12 answers per half.

Run from the project folder:
    .venv/Scripts/python.exe experiments/21_ordinary_sentences.py
"""

import importlib
import random
import sys
import time

import torch

from blank import handover, kept_without, kind_of_answer
from lab import STAGES, device, read, tokenizer

LENGTH, SENTENCES, BATCH, LEAST = 24, 480, 32, 0.2
SAVED = importlib.import_module("08_ordinary_text").SAVES / "ordinary_sentences.pt"


def choose():
    """Spread over articles: one sentence each, then a second one, until there are enough."""
    everything = importlib.import_module("08_ordinary_text").sentences()
    rng = random.Random(21)
    rng.shuffle(everything)
    seen, order = {}, []
    for article, text in everything:
        ids = tokenizer(text).input_ids
        if len(ids) > LENGTH and "<unk>" not in text:
            seen[article] = seen.get(article, 0) + 1
            order.append((seen[article], article, ids[:LENGTH]))
    order.sort(key=lambda x: x[0])
    rows = []
    for at in range(0, len(order), 64):
        part = order[at : at + 64]
        chance = read(torch.tensor([x[2] for x in part], device=device))[1]
        rows += [(article, ids) for (_, article, ids), c in zip(part, chance.max(-1).values.exp().tolist()) if c >= LEAST]
        if len(rows) >= SENTENCES:
            return rows[:SENTENCES], at + 64


def averages(ids):
    """[stage, number] for the first piece (it holds unusually large numbers), and for the others."""
    first, rest = 0, 0
    for at in range(0, len(ids), BATCH):
        held = read(ids[at : at + BATCH])[0]
        first, rest = first + held[:, :, 0].sum(0), rest + held[:, :, 1:].mean(2).sum(0)
    return first / len(ids), rest / len(ids)


def measure(ids, first, rest):
    last = ids.shape[1] - 1
    out = {"words": [], "average": [], "other": [], "answer": [], "chance": []}
    for at in range(0, len(ids), BATCH):
        held, chance = read(ids[at : at + BATCH])
        answer = chance.argmax(-1)
        blank = rest[None, :, None].expand_as(held).clone()
        blank[:, :, 0] = first
        other = held.roll(1, 0)
        out["words"].append(torch.stack([kept_without(held, chance, answer, 0, [p], blank[:, 0]) for p in range(last)], 1).cpu())
        for name, b in (("average", blank), ("other", other)):
            out[name].append(torch.stack([kept_without(held, chance, answer, s, range(last), b[:, s]) for s in range(STAGES)], 1).cpu())
        out["answer"].append(answer.cpu())
        out["chance"].append(chance.max(-1).values.exp().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    start = time.time()
    rows, tried = choose()
    ids = torch.tensor([r[1] for r in rows], device=device)
    first, rest = averages(ids)
    print(f"{len(rows)} sentences from {len({a for a, _ in rows})} articles ({len(rows) / tried:.0%} of those tried had an answer above {LEAST:.0%}).", flush=True)
    got = measure(ids, first, rest)
    e = importlib.import_module("15_change_a_fact")
    capitals = measure(e.taught, first, rest)
    texts = [tokenizer.decode(i) for i in ids.tolist()]
    kinds = [kind_of_answer(t, tokenizer.decode(a)) for t, a in zip(texts, got["answer"].tolist())]
    torch.save(dict(rows=rows, got=got, capitals=capitals, kinds=kinds), SAVED)
    print(f"Measured in {time.time() - start:.0f} seconds. Saved.")


def report():
    saved = torch.load(SAVED, weights_only=False)
    rows, got, capitals, kinds = (saved[k] for k in ("rows", "got", "capitals", "kinds"))
    median = lambda x: x.float().quantile(0.5).item()

    deciding = (got["words"] <= 0.5).sum(1)
    print("\n1. How many pieces decide the answer (the last piece not counted)?")
    print("   " + "   ".join(f"{t} {((deciding >= a) & (deciding <= b)).float().mean():.0%}" for t, a, b in
                            [("none", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7 or more", 7, 99)]))
    few = (deciding <= 3).float().mean().item()
    print(f"   3 or fewer: {few:.0%} -> {'few words decide' if few >= 0.5 else 'NOT few words'}.   Capitals, for comparison: median {median((capitals['words'] <= 0.5).sum(1)):.0f}")
    lost = got["words"] <= 0.5
    back = torch.arange(LENGTH - 1, 0, -1)
    print(f"   Deciding pieces are {median(back.expand_as(lost)[lost]):.0f} pieces back (median); {(back.expand_as(lost)[lost] <= 3).float().mean():.0%} within 3 pieces.")

    print("\n2. Handover: from which stage is the last piece enough?")
    print(f"   {'':34}{'stage 0':>9}{'1-7':>7}{'8-13':>7}{'14-19':>7}{'20-23':>7}{'never':>7}{'median':>8}")
    for title, kept in [("ordinary, average as blank", got["average"]), ("ordinary, other sentence as blank", got["other"]),
                        ("capitals, average as blank", capitals["average"])]:
        h = handover(kept)
        print(f"   {title:34}" + "".join(f"{((h >= a) & (h <= b)).float().mean():{w}.0%}" for a, b, w in [(0, 0, 9), (1, 7, 7), (8, 13, 7), (14, 19, 7), (20, 23, 7), (24, 24, 7)]) + f"{median(h):8.0f}")
    h = handover(got["average"])
    late = (h >= 14).float().mean().item()
    print(f"   Stage 14 or later: {late:.0%} -> {'general' if late >= 0.75 else 'NOT general' if late < 0.5 else 'in between'}")

    print("\n3. Kinds of answers")
    articles = sorted({a for a, _ in rows})
    random.Random(0).shuffle(articles)
    first = set(articles[: len(articles) // 2])
    half = torch.tensor([a in first for a, _ in rows])
    names = sorted(set(kinds))
    label = torch.tensor([names.index(k) for k in kinds])
    print(f"   {'':16}{'cases':>7}{'deciding':>10}{'handover: half 1':>18}{'half 2':>8}{'chance':>8}   examples")
    for n, name in enumerate(names):
        me = label == n
        some = [tokenizer.decode(a).strip() for a in got["answer"][me][:6].tolist()]
        halves = [median(h[me & x]) if (me & x).any() else float("nan") for x in (half, ~half)]
        print(f"   {name:16}{me.sum():7}{median(deciding[me]):10.0f}{halves[0]:18.0f}{halves[1]:8.0f}{median(got['chance'][me]):8.0%}   {', '.join(some)}")

    big = [n for n in range(len(names)) if all((label[x] == n).sum() >= 12 for x in (half, ~half))]

    def differing(label):
        m = [[median(h[x & (label == n)]) for n in big] for x in (half, ~half)]
        return [(names[a], names[b]) for i, a in enumerate(big) for j, b in enumerate(big) if m[0][i] - m[0][j] >= 4 and m[1][i] - m[1][j] >= 4]

    found = differing(label)
    luck = 0
    for i in range(1000):
        g, mixed = torch.Generator().manual_seed(i), label.clone()
        for x in (half, ~half):
            where = x.nonzero()[:, 0]
            mixed[where] = label[where[torch.randperm(len(where), generator=g)]]
        luck += bool(differing(mixed))
    print(f"   Later than, in both halves: {'; '.join(f'{a} > {b}' for a, b in found) or 'none'}")
    print(f"   Shuffled kinds give such a pair in {luck / 1000:.1%} -> {'kinds DIFFER' if found and luck < 50 else 'no difference shown'}")


if __name__ == "__main__":
    if "report" not in sys.argv:  # "report" only reads what was measured before
        main()
    report()
