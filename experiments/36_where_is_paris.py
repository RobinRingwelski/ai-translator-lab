"""Where does the AI look up that the capital of France is Paris?

A fact is what exists only for a country AND a question together. With two
questions both AIs really answer (capital, language) and countries F and G:
    country difference   (G - F, asked for the capital)
    leftover             (G - F, asked for the capital) - (G - F, asked for the language)
In the leftover everything that only says "Germany, not France" cancels out, and
so does the question. "Berlin, not Paris" stays.

We measure what the LAST word holds between all steps: before the lookers and
before the thinker of every layer.
  Test A: add the leftover to the capital question about F. Does it say G's capital?
  Test B: add the country difference to the LANGUAGE question about F. G's
     language: only the country was in it. G's capital: the finished fact was.
Guaranteed by design, so no finding: A is 0% at the start (the last word is the
same everywhere) and about 100% at the end. Only the place says something.
(Afterwards: "about 100% at the end" was WRONG, see 37. A never got above 2%. It
would only be true if "Paris" could not be in what France has in both questions.)

"Capital" and "language" are what the untouched model itself answers. Countries
that are one piece, in two halves: "choose" and "judge". Pairs differ in both.

Rules, fixed before running, needed in BOTH models, on the half "judge":
  1. A goes from <= 10% to >= 50% within 4 layers (8 steps).
  2. Before A reaches 50%, there is a point where B gives G's language >= 50%
     and G's capital < 10%: the country is there, the fact is not.
  3. Of the whole rise of A, >= 2/3 happens in steps of thinkers. If it is the
     lookers, the fact was already waiting at the country word.
  4. Take the leftover away from only 3 thinkers (the three with the largest rise
     on "choose"): >= half of the capitals are lost, and at least twice as many
     as for 3 random other thinkers of the second half (average of 20 sets).
     Without its leftover a thinker gives: what it gives for this country in the
     language question + the average difference between the two questions, over
     the other countries.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/36_where_is_paris.py
"""

import random

import torch

from fingerprint import carry_last, replace_thinkers, steps_of
from lab import LEAD, STAGES, device, read, tokenizer
from parts import read_parts
from which_model import NAME

COUNTRIES = """France Germany Italy Spain Japan China Egypt Poland Greece Sweden Denmark Turkey Cuba Peru Austria Ireland
 Norway Finland Russia Iran Iraq Portugal Hungary Thailand Vietnam Israel Korea Ukraine Romania Bulgaria Netherlands Serbia
 Croatia Iceland Indonesia Bangladesh Pakistan Brazil Mongolia Albania Lebanon Syria Kenya Chile""".split()
QUESTIONS = {"capital": "The capital city of {} is called", "language": "The language spoken in {} is called"}


def ask(kind, countries):
    ids = torch.tensor([LEAD + tokenizer(QUESTIONS[kind].format(c)).input_ids for c in countries], device=device)
    held, chance = read(ids)
    looks, thoughts = read_parts(ids)
    return {"held": held, "steps": steps_of(held, looks, thoughts), "thoughts": thoughts, "answer": chance.argmax(-1)}


def is_name(piece):
    word = tokenizer.decode(piece)
    return word[:1] == " " and word[1:2].isupper()


def curves(cap, lan, pairs):
    """Per point: A says G's capital, A stays with F's, B says G's capital, B says G's language, B stays with F's language."""
    f, g = pairs.T
    out = []
    for p in range(2 * STAGES + 1):
        country = cap["steps"][g, p] - cap["steps"][f, p]
        leftover = country - (lan["steps"][g, p] - lan["steps"][f, p])
        a = torch.cat([carry_last(cap["held"][f[i]], p, cap["steps"][f[i], p] + leftover[i]).argmax(-1) for i in torch.arange(len(f)).split(64)])
        b = torch.cat([carry_last(lan["held"][f[i]], p, lan["steps"][f[i], p] + country[i]).argmax(-1) for i in torch.arange(len(f)).split(64)])
        out.append([(a == cap["answer"][g]).float().mean().item(), (a == cap["answer"][f]).float().mean().item(),
                    (b == cap["answer"][g]).float().mean().item(), (b == lan["answer"][g]).float().mean().item(), (b == lan["answer"][f]).float().mean().item()])
    return torch.tensor(out)


def without_leftover(cap, lan, rows, thinkers):
    """Share of the capitals that are lost, and what is said instead."""
    shift = cap["thoughts"] - lan["thoughts"]
    n = len(shift)
    usual = (shift.sum(0) - shift) / (n - 1)  # of the other countries
    plain = (lan["thoughts"] + usual)[rows].transpose(0, 1)  # [layer, country, number]
    said = replace_thinkers(cap["held"][rows], plain, thinkers).argmax(-1)
    return (said != cap["answer"][rows]).float().mean().item(), said


def main():
    one_piece = [c for c in COUNTRIES if len(tokenizer(" " + c).input_ids) == 1]
    cap, lan = ask("capital", one_piece), ask("language", one_piece)
    good = [i for i in range(len(one_piece)) if is_name(cap["answer"][i]) and is_name(lan["answer"][i])
            and (cap["answer"] == cap["answer"][i]).sum() == 1 and cap["answer"][i] != lan["answer"][i]]
    spell = lambda x: tokenizer.decode(x).strip()
    print(f"{NAME}: {len(good)} usable countries: " + ", ".join(f"{one_piece[i]} ({spell(cap['answer'][i])}, {spell(lan['answer'][i])})" for i in good))
    pick = lambda d: {k: v[good] for k, v in d.items()}
    cap, lan = pick(cap), pick(lan)
    order = random.Random(36).sample(range(len(good)), len(good))
    halves = {"choose": order[: len(good) // 2], "judge": order[len(good) // 2 :]}

    c = {}
    for k, rows in halves.items():
        pairs = torch.tensor([(f, g) for f in rows for g in rows if lan["answer"][f] != lan["answer"][g]
                              and f != g])
        c[k] = curves(cap, lan, pairs)
        print(f"{k}: {len(rows)} countries, {len(pairs)} pairs")
    name = lambda p: "the end" if p == 2 * STAGES else f"before {'thinker' if p % 2 else 'lookers'} {p // 2}"
    j = c["judge"]
    print(f"\nHalf judge{'':20}{'A: leftover into the capital question':^42}{'B: country difference into the language question':^52}\n{'':28}{'other capital':>16}{'own capital':>14}{'other capital':>20}{'other language':>17}{'own language':>15}")
    for p in range(len(j)):
        if p >= STAGES or p % 8 == 0:
            print(f"   {name(p):25}" + "".join(f"{x:{w}.0%}" for x, w in zip(j[p].tolist(), (16, 14, 20, 17, 15))))

    a = j[:, 0]
    if a.max() < 0.5:
        print(f"\n-> {NAME}: rule 1 NOT true, A never gets above {a.max():.0%}. Rules 2 to 4 need a point where it tips, so they cannot be judged.")
        return
    middle = (a >= 0.5).nonzero()[0].item()
    low = (a[:middle] <= 0.1).nonzero()[-1].item()
    before = [p for p in range(middle) if j[p, 3] >= 0.5 and j[p, 2] < 0.1]
    rise = a.diff()
    by_thinkers = rise[1::2].sum().item() / rise.sum().item()
    strongest = (c["choose"][:, 0].diff()[1::2]).topk(3).indices.sort().values.tolist()
    rows = torch.tensor(halves["judge"], device=device)
    lost, said = without_leftover(cap, lan, rows, strongest)
    others = [n for n in range(STAGES // 2, STAGES) if n not in strongest]
    rng = random.Random(0)
    luck = [without_leftover(cap, lan, rows, sorted(rng.sample(others, 3)))[0] for _ in range(20)]

    print(f"\n1. A passes 50% {name(middle)}, it was last <= 10% {name(low)}: {middle - low} steps (half choose passes 50% {name((c['choose'][:, 0] >= 0.5).nonzero()[0].item())})")
    print("2. The country without the fact: " + (f"{len(before)} points, from {name(before[0])} to {name(before[-1])}" if before else "nowhere"))
    print(f"3. Thinkers do {by_thinkers:.0%} of the rise, lookers {1 - by_thinkers:.0%}. Largest steps: " + ", ".join(f"{'thinker' if p % 2 else 'lookers'} {p // 2} {100 * rise[p]:+.0f}" for p in rise.topk(6).indices.tolist()))
    print(f"4. Without the leftover of thinkers {strongest}: {lost:.0%} of the capitals lost. 3 random others: {sum(luck) / 20:.0%} (at most {max(luck):.0%})")
    print("   It then says: " + ", ".join(f"{spell(x)} for {spell(y)}" for x, y in zip(said, cap["answer"][rows])))
    ok = [middle - low <= 8, bool(before), by_thinkers >= 2 / 3, lost >= 0.5 and lost >= 2 * sum(luck) / 20]
    print(f"\n-> {NAME}: " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in enumerate(ok, 1)))


if __name__ == "__main__":
    main()
