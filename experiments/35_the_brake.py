"""Does the last thinker's special piece hold common words back when they do not fit?

The guess from 34. There, common answers lost about half their chance when the
last thinker gave only its special piece. Words as before:
    habit      the average of what the last thinker gives at the last word
    special    what this sentence gives minus the habit
Habit plus special is the untouched model. So the effect of the special piece is
the untouched model compared with the habit alone.

"Fits": not judged by the model, but by the text. If the piece that really came
next is rare (up to 1000 times in our text), common words did not fit there. If
it is common (over 10,000 times), a common word did.
"Odds": the chance of ALL common pieces together against all others, as a
logarithm. 0.5 less is 1.6 times lower odds.
2000 sentences not used in 33 or 34, other articles than those for the averages.

Rules, fixed before running. The guess holds only if all are true in BOTH models:
  1. It brakes. A rare piece came next: adding the special piece lowers the odds
     by >= 0.5 on average.
  2. It chooses when. That is >= 0.5 more than when a common piece came next.
     Pairs whose odds with the habit alone are equal (within 0.3).
  3. It is about this sentence. A rare piece came next: the special piece of
     another sentence lowers the odds by >= 0.5 less.
  4. 1 and 2 also with the strict habit (built only from rare answers).
  Shuffled signs must reach each difference in < 1% of 1000 tries.
Also shown: 1 and 2 for every other late thinker.

Run from the project folder, after 33 ("report" re-reads the measurements):
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/35_the_brake.py [report]
"""

import importlib
import sys
from collections import defaultdict

import torch

from which_model import NAME, SAVES

second = importlib.import_module("33_second_ai")
SAVED = SAVES / "brake.pt"
USED, NEW, BAR = 3500, 2000, 0.5


def odds_of(log_chance, common):
    """log(chance of all common pieces / chance of all others), per sentence."""
    return log_chance[:, common].logsumexp(-1) - log_chance[:, ~common].logsumexp(-1)


def pairs_of(before, one, two):
    """Pairs of a sentence from each group with equal odds before. The closest first, every sentence once."""
    a, b = one.nonzero()[:, 0], two.nonzero()[:, 0]
    away = (before[a][:, None] - before[b]).abs()
    i, j = (away <= 0.3).nonzero().T
    taken, pairs = set(), []
    for k in away[i, j].argsort(stable=True).tolist():
        x, y = a[i[k]].item(), b[j[k]].item()
        if x not in taken and y not in taken:
            taken |= {x, y}
            pairs.append((x, y))
    return torch.tensor(pairs, dtype=torch.long).view(-1, 2)


def judge(gap):
    margin = gap[torch.randint(len(gap), (2000, len(gap)), generator=torch.Generator().manual_seed(1))].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
    return {"gap": gap.mean().item(), "margin": margin, "luck": second.luck(gap), "many": len(gap),
            "true": gap.mean().item() >= BAR and second.luck(gap) < 0.01}


def brakes_and_chooses(before, after, rare, common):
    """Rules 1 and 2. before: odds with the habit alone. after: with the special piece added."""
    drop = before - after
    x, y = pairs_of(before, rare, common).T
    return judge(drop[rare]), judge(drop[x] - drop[y])


def measure():
    import lab
    import parts
    from fingerprint import replace_thinkers

    second.SENTENCES = USED + NEW
    sets, log_common = second.sentences_for(lab, keep_next=1)
    judged = sets["judge"][USED:]
    assert len(judged) == NEW
    habits, many = importlib.import_module("34_the_last_thinker").habits_of(lab, parts, [r[:-1] for r in sets["averages"][:2000]], log_common)
    common, last = log_common > second.COMMON, lab.STAGES - 1
    spell = [lab.tokenizer.decode(i) for i in common.nonzero()[:, 0].tolist()]
    print(f"{NAME}: {NEW} new sentences, averages from {many} answers. The {len(spell)} common pieces: {' '.join(map(repr, spell))}", flush=True)

    out, by_length = defaultdict(list), defaultdict(list)
    for r in judged:
        by_length[len(r)].append(r)
    for some in by_length.values():
        rows = torch.tensor(some, device=lab.device)
        real = torch.cat([parts.read_parts(rows[at : at + 32, :-1])[1][:, last] for at in range(0, len(rows), 32)])
        for at in range(0, len(rows), 32):
            ids = rows[at : at + 32, :-1]
            held, chance = lab.read(ids)
            out["next"].append(log_common[rows[at : at + 32, -1]].cpu())
            out["after"].append(odds_of(chance, common).cpu())
            for n in second.late_layers(lab.STAGES):
                out["fair", n].append(odds_of(replace_thinkers(held, habits["fair"], [n]), common).cpu())
            out["strict", last].append(odds_of(replace_thinkers(held, habits["strict"], [last]), common).cpu())
            # habit + the special piece of another sentence = what that sentence gives
            out["other"].append(odds_of(replace_thinkers(held, {last: real.roll(1, 0)[at : at + 32]}, [last]), common).cpu())
            out["nothing"].append(odds_of(replace_thinkers(held, {last: torch.zeros_like(real[:1])}, [last]), common).cpu())
        out["alone"].append(torch.tensor([len(rows) == 1] * len(rows)))
    torch.save({**{k: torch.cat(v) for k, v in out.items()}, "last": last}, SAVED)


def report():
    s = torch.load(SAVED, weights_only=False)
    last, rare, common = s["last"], s["next"] <= second.RARE, s["next"] > second.COMMON
    chance = lambda o: o.sigmoid().mean().item()
    print(f"\n{NAME}, thinker {last}. Chance of all common pieces together, on average, when a rare ({rare.sum()}) / common ({common.sum()}) piece really came next")
    for name, o in (("nothing", s["nothing"]), ("habit alone", s["fair", last]), ("habit + own special", s["after"]), ("habit + other special", s["other"])):
        print(f"   {name:24}{chance(o[rare]):5.0%} / {chance(o[common]):4.0%}     odds {o[rare].mean():+.2f} / {o[common].mean():+.2f}")

    def show(title, r):
        print(f"{title:50}{r['gap']:+6.2f} (95% margin {r['margin'][0]:+.2f} to {r['margin'][1]:+.2f}, {r['many']} cases), shuffled {r['luck']:.1%} -> {'true' if r['true'] else 'NOT true'}")
        return r["true"]

    one, two = brakes_and_chooses(s["fair", last], s["after"], rare, common)
    print("\nHow much lower the odds of common words get")
    ok = {1: show("1. it brakes when a rare piece came next", one), 2: show("2. more than when a common piece came next", two)}
    me = rare & ~s["alone"]
    ok[3] = show("3. more than another sentence's special piece", judge((s["other"] - s["after"])[me]))
    one, two = brakes_and_chooses(s["strict", last], s["after"], rare, common)
    ok[4] = show("4. strict habit, rule 1", one) & show("   strict habit, rule 2", two)

    print("\nThe other late thinkers: brakes when rare came next / more than when common came next")
    for n in sorted(k[1] for k in s if isinstance(k, tuple) and k[0] == "fair"):
        one, two = brakes_and_chooses(s["fair", n], s["after"], rare, common)
        print(f"   {n:3}  {one['gap']:+.2f} / {two['gap']:+.2f}")
    print(f"\n-> {NAME}: " + ", ".join(f"rule {n} {'true' if x else 'NOT true'}" for n, x in ok.items()) + f": {'HOLDS here' if all(ok.values()) else 'does NOT hold as a whole'}")


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    report()
