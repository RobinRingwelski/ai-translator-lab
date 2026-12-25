"""Does what we read from the lookers predict what the AI says next, on ordinary sentences?

The translator: the 3 lookers of 47, chosen there on countries and not chosen
again. What they bring to the last word, minus what they bring on average, is
read straight through the word list. The 10 highest words are the reading.
Hit = the word the AI itself says next is among them (a space or a capital more
or less does not count).

Sentences: Wikipedia, cut at a random place, never used before (2000 per AI). The
averages come from 1000 sentences of other articles. "Rare" = at most 1000 times
in our text. "New" = the word is not yet in the sentence, so it cannot be copied.

Rules, fixed before running, on answers that are rare and new, needed in BOTH:
  1. It predicts: >= 25% hits. 3 random other lookers of the second half at most
     half of that (average of 20 sets), the reading of another sentence <= 2%.
  2. It knows when it knows: in the quarter with the strongest readings (the
     border comes from the other 1000 sentences) >= 50% hits.
  3. It matters: with the average in the place of what these lookers bring, >=
     30% of the hits change their answer, and at least twice as many as misses.
  4. It adds something: where the last word itself, read in the same way just
     before these lookers, does not have the answer yet, >= 15% hits.
All four true: a working first translator for ordinary text. Rule 1 not true: no
translator for ordinary text, however nice the examples of 48 were.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/49_test_the_translator.py
"""

import importlib
import random
from collections import defaultdict

import torch

import lab
from cool import rest
from lab import STAGES, device, model, read, tokenizer
from parts import HEADS, looker_adds, read_parts, swap_parts
from which_model import NAME

second = importlib.import_module("33_second_ai")
LOOKERS = {"Qwen2.5-0.5B": [(21, 6), (21, 1), (20, 5)], "SmolLM2-360M": [(26, 10), (26, 9), (27, 10)]}
USED, NEW, TOP = 4000, 2000, 10  # 33 and 35 used the first 4000 of this set


def plain(piece):
    return tokenizer.decode(piece).strip().lower()


def reading(own):
    """What this would add to the score of every word: [row, word]"""
    table = model.lm_head.weight.detach()
    return own * model.model.norm.weight.detach() @ (table - table.mean(0)).T


def hits(score, answers):
    """Is the answer among the highest words? Compared as plain text."""
    return torch.tensor([bool(plain(a)) and plain(a) in {plain(x) for x in row} for a, row in zip(answers.tolist(), score.topk(TOP).indices.tolist())])


def is_new(row, answer):
    """The answer is not yet in the sentence, not even as a part of a word."""
    return bool(plain(answer)) and plain(answer) not in tokenizer.decode(row).lower()


@torch.no_grad()
def collect(rows):
    """For every sentence: the lookers at the last word, the last word itself before the translator, the answer, how sure."""
    first, by_length, out = min(n for n, _ in LOOKERS[NAME]), defaultdict(list), defaultdict(list)
    for r in rows:
        by_length[len(r)].append(r)
    for some in by_length.values():
        for at in range(0, len(some), 32):
            ids = torch.tensor(some[at : at + 32], device=device)
            held, chance = read(ids)
            looks, _ = read_parts(ids)
            out["looks"].append(looks.cpu())
            out["before"].append(held[:, first, -1].cpu())
            out["answer"].append(chance.argmax(-1).cpu())
            out["sure"].append(chance.max(-1).values.exp().cpu())
            out["rows"] += some[at : at + 32]
            rest()
    return {k: v if k == "rows" else torch.cat(v) for k, v in out.items()}


def brings(looks, usual, lookers):
    """What these lookers together bring, minus their average."""
    return sum(looker_adds((looks[:, [n]] - usual[None, [n]]).to(device).expand(-1, n + 1, -1, -1), n, h) for n, h in lookers)


@torch.no_grad()
def changed(s, usual, lookers):
    """For which sentences does the answer change if these lookers bring only their average?"""
    out, places = torch.zeros(len(s["rows"]), dtype=torch.bool), defaultdict(list)
    for i, r in enumerate(s["rows"]):
        places[len(r)].append(i)
    for where in places.values():
        for at in range(0, len(where), 32):
            some = where[at : at + 32]
            ids = torch.tensor([s["rows"][i] for i in some], device=device)
            given = usual.to(device).expand(len(some), -1, -1, -1)
            out[some] = swap_parts(read(ids)[0], given, None, lookers, []).argmax(-1).cpu() != s["answer"][some]
    return out


def load():
    second.SENTENCES = USED + NEW
    sets, log_common = second.sentences_for(lab)
    assert len(sets["judge"]) == USED + NEW, len(sets["judge"])
    return collect(sets["averages"][-1000:]), collect(sets["judge"][USED:]), log_common.cpu()


def rate(x, where):
    return x[where].float().mean().item()


def main():
    other, s, log_common = load()
    lookers, answer = LOOKERS[NAME], s["answer"]
    usual = other["looks"].mean(0)
    score = reading(brings(s["looks"], usual, lookers))
    hit = hits(score, answer)
    strong = score.max(-1).values.cpu() >= reading(brings(other["looks"], usual, lookers)).max(-1).values.quantile(0.75).cpu()
    rng = random.Random(0)
    pool = [(n, h) for n in range(STAGES // 2, STAGES) for h in range(HEADS) if (n, h) not in lookers]
    by_luck = torch.stack([hits(reading(brings(s["looks"], usual, rng.sample(pool, 3))), answer) for _ in range(20)]).float().mean(0)
    mixed = hits(score.roll(1, 0), answer)
    before = hits(reading((s["before"] - other["before"].mean(0)).to(device)), answer)
    turned = changed(s, usual, lookers)

    rare = log_common[answer] <= second.RARE
    new = torch.tensor([is_new(r, a) for r, a in zip(s["rows"], answer.tolist())])
    print(f"{NAME}, lookers {lookers}. {len(answer)} new sentences\n{'the AI says':26}{'sentences':>10}{'sure':>7}{'hits':>7}{'random lookers':>16}{'other sentence':>16}{'strong quarter':>20}{'already before':>16}{'hits where not':>16}{'changed: hits':>15}{'misses':>8}")
    for name, w in (("rare and new (the rules)", rare & new), ("rare, already there", rare & ~new), ("in between", ~rare & (log_common[answer] <= second.COMMON)), ("common", log_common[answer] > second.COMMON)):
        print(f"{name:26}{w.sum():10}{s['sure'][w].mean():7.0%}{rate(hit, w):7.0%}{by_luck[w].mean():16.0%}{rate(mixed, w):16.1%}{f'{rate(hit, w & strong):.0%} of {(w & strong).sum()}':>20}{rate(before, w):16.0%}{rate(hit, w & ~before):16.0%}{rate(turned, w & hit):15.0%}{rate(turned, w & ~hit):8.0%}")
    w = rare & new
    ok = [rate(hit, w) >= 0.25 and by_luck[w].mean() <= rate(hit, w) / 2 and rate(mixed, w) <= 0.02, rate(hit, w & strong) >= 0.5,
          rate(turned, w & hit) >= 0.3 and rate(turned, w & hit) >= 2 * rate(turned, w & ~hit), rate(hit, w & ~before) >= 0.15]
    print(f"-> {NAME}: " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in enumerate(ok, 1)))
    print("\nThe first 12 of the strong quarter, rare and new. Last piece -> reading (first 6) | the AI says")
    for i in (w & strong).nonzero()[:12, 0].tolist():
        print(f"   {tokenizer.decode(s['rows'][i][-1]).strip():14} -> " + ", ".join(tokenizer.decode(x).strip() for x in score[i].topk(6).indices) + f" | {tokenizer.decode(answer[i]).strip()} {'HIT' if hit[i] else ''}")


if __name__ == "__main__":
    main()
