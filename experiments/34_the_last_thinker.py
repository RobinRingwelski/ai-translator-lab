"""Does the very last thinker carry most of the habit?

33 showed afterwards, without a rule, that what the last thinker does on average
pushes harder towards common words than the whole late group. Here is the test,
for whatever model LAB_MODEL names. Words as in 32:
    habit      the average of what a thinker gives at the last word
    special    what this sentence gives minus the habit
1500 sentences not used in 33, other articles than those for the averages.
Averages: half from rare and half from common answers ("fair"), or only from
rare answers ("strict").

Rules, fixed before running. The claim holds only if all are true in BOTH models:
  1. From nothing to its fair habit, the last thinker alone moves the whole
     leaning towards common words by >= 0.2, and at least twice as much as any
     other single thinker in the second half of the layers.
  2. The same with the strict habit.
  3. That is at least half of what the late group of 33 and all thinkers after
     it (the last one included) do together.
  4. For the last thinker alone: rare answers keep >= 10 points more with only
     the special piece than with only the habit, and common answers >= 10 points
     more the other way round. Shuffled < 1%. With the fair AND the strict habit.
Also shown: the habit read straight as words. For the last thinker that is fair,
because only the reading of the next word comes after it.

Run from the project folder, after 33 ("report" re-reads the measurements):
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/34_the_last_thinker.py [report]
"""

import importlib
import sys
from collections import defaultdict

import torch

from which_model import NAME, SAVES

second = importlib.import_module("33_second_ai")
SAVED = SAVES / "last_thinker.pt"
USED, NEW = 2000, 1500


def habits_of(lab, parts, rows, log_common):
    """The fair and the strict habit of every thinker: [layer, number]"""
    total, many = {}, defaultdict(int)
    for part in second.batches(rows):
        ids = torch.tensor(part, device=lab.device)
        common = log_common[lab.read(ids)[1].argmax(-1)]
        thoughts = parts.read_parts(ids)[1]
        for k, me in (("rare", common <= second.RARE), ("common", common > second.COMMON)):
            total[k] = total.get(k, 0) + thoughts[me].sum(0)
            many[k] += me.sum().item()
    strict = total["rare"] / many["rare"]
    return {"fair": (strict + total["common"] / many["common"]) / 2, "strict": strict}, dict(many)


def measure():
    import lab
    import parts
    from fingerprint import replace_thinkers

    first = torch.load(second.SAVED, weights_only=False)["first"]
    second.SENTENCES = USED + NEW
    sets, log_common = second.sentences_for(lab)
    judge = sets["judge"][USED:]
    assert len(judge) == NEW

    habits, many = habits_of(lab, parts, sets["averages"][:USED], log_common)
    nothing, last = torch.zeros_like(habits["fair"]), lab.STAGES - 1
    print(f"{NAME}: {len(judge)} new sentences, averages from {many} answers.", flush=True)

    singles, together = second.late_layers(lab.STAGES), list(range(first, lab.STAGES))
    out = defaultdict(list)
    for part in second.batches(judge):
        ids = torch.tensor(part, device=lab.device)
        held, chance = lab.read(ids)
        real = parts.read_parts(ids)[1][:, last]
        top = chance.max(-1)
        out["common"].append(log_common[top.indices].cpu())
        jobs = {(k, n): (x, [n]) for n in singles for k, x in (*habits.items(), ("nothing", nothing))}
        jobs |= {(k, "together"): (x, together) for k, x in (*habits.items(), ("nothing", nothing))}
        for k, x in habits.items():
            jobs["special " + k, last] = ({last: real - x[last]}, [last])
        for name, (x, which) in jobs.items():
            now = replace_thinkers(held, x, which)
            out[name, "lean"].append((now.exp() @ log_common).cpu())
            if which == [last]:
                out[name, "kept"].append((now.gather(1, top.indices[:, None])[:, 0] - top.values).exp().clamp(0, 2).cpu())
    s = {k: torch.cat(v) for k, v in out.items()}

    words = lab.model.lm_head.weight.detach()
    seen = log_common > 1
    s["words"] = {}
    for k, x in habits.items():
        score = (words @ x[last])[seen]
        order = score.argsort(descending=True)
        spell = lambda i: [lab.tokenizer.decode(a) for a in seen.nonzero()[:, 0][i].tolist()]
        s["words"][k] = (torch.corrcoef(torch.stack([score, log_common[seen]]))[0, 1].item(), spell(order[:15]), spell(order[-15:]))
    torch.save({**s, "last": last, "singles": singles, "first": first}, SAVED)


def report():
    s = torch.load(SAVED, weights_only=False)
    last, singles = s["last"], s["singles"]
    lean = lambda k, n: s[(k, n), "lean"]
    push = {k: {n: (lean(k, n) - lean("nothing", n)).mean().item() for n in [*singles, "together"]} for k in ("fair", "strict")}
    print(f"\n{NAME}: how far the habit alone moves the leaning to common words")
    print("   thinker  " + "".join(f"{n:>7}" for n in singles) + f"{'  ' + str(s['first']) + '-' + str(last) + ' together':>18}")
    for k in push:
        print(f"   {k:9}" + "".join(f"{push[k][n]:+7.2f}" for n in singles) + f"{push[k]['together']:+18.2f}")
    ok = {}
    for rule, k in ((1, "fair"), (2, "strict")):
        ok[rule] = push[k][last] >= 0.2 and push[k][last] >= 2 * max(push[k][n] for n in singles if n != last)
    ok[3] = push["fair"][last] >= push["fair"]["together"] / 2

    rare, common = s["common"] <= second.RARE, s["common"] > second.COMMON
    print(f"\nThinker {last} alone gives only one of the two. Chance kept: rare answers ({rare.sum()}) / common answers ({common.sum()})")
    kept = lambda k: s[(k, last), "kept"]
    print(f"   {'nothing':16}{kept('nothing')[rare].mean():5.0%} / {kept('nothing')[common].mean():.0%}")
    four = []
    for k in ("fair", "strict"):
        print(f"   {'habit, ' + k:16}{kept(k)[rare].mean():5.0%} / {kept(k)[common].mean():.0%}")
        print(f"   {'special, ' + k:16}{kept('special ' + k)[rare].mean():5.0%} / {kept('special ' + k)[common].mean():.0%}")
        for name, gap in (("rare: special minus habit", (kept("special " + k) - kept(k))[rare]), ("common: habit minus special", (kept(k) - kept("special " + k))[common])):
            margin = gap[torch.randint(len(gap), (2000, len(gap)), generator=torch.Generator().manual_seed(1))].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
            four.append(gap.mean().item() >= 0.10 and second.luck(gap) < 0.01)
            print(f"      {name:29}{100 * gap.mean():+6.1f} points (95% margin {100 * margin[0]:+.0f} to {100 * margin[1]:+.0f}), shuffled {second.luck(gap):.1%} -> {'true' if four[-1] else 'NOT true'}")
    ok[4] = all(four)
    for k, (r, most, least) in s["words"].items():
        print(f"\nThe {k} habit read as words: goes with how common a word is {r:+.2f}\n   most pushed:  {' '.join(map(repr, most))}\n   least pushed: {' '.join(map(repr, least))}")
    print(f"\n-> {NAME}: " + ", ".join(f"rule {n} {'true' if x else 'NOT true'}" for n, x in ok.items()) + f": {'HOLDS here' if all(ok.values()) else 'does NOT hold as a whole'}")


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    report()
