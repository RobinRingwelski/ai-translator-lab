"""Do thinkers 19 to 22 do two things: a habit, and something special per sentence?

The picture from 30, a guess until now. What the four thinkers give at the last
word is split in two:
    habit      their fair average (half rare, half common answers, from 24)
    special    what this sentence gives minus the habit
We put in only one of them. 2000 sentences not used in 24, 28, 29, 30 or 31.
Rare answer: up to 1000 times in our text. Common: over 10,000 times.
"Kept" = 1 - the share of the answer's chance that is lost.

Predictions, fixed before running. A difference counts from 10 points, with
shuffled signs reaching it in < 1% of 1000 tries:
  1. Habit alone moves the whole leaning towards common words by >= 0.2 compared
     with nothing, and at least twice as much as for groups 11-14 and 15-18.
  2. Rare answers: special alone keeps more than habit alone.
  3. Common answers: habit alone keeps more than special alone.
  4. Rare answers: their own special keeps more than the special of another sentence.
The picture holds only if all four come true.

Added after seeing that all four came true, rules fixed before running these:
  "strict": the habit is half built from common answers, which may be why it
  helps them. Now it is built ONLY from rare answers. 1 and 3 must still hold.
  "equally sure": rare and common answers paired within 10 points of certainty.
  2 and 3 must still hold.

Run from the project folder, after 24:
    .venv/Scripts/python.exe experiments/32_habit_and_special.py
    .venv/Scripts/python.exe experiments/32_habit_and_special.py report
    .venv/Scripts/python.exe experiments/32_habit_and_special.py strict
    .venv/Scripts/python.exe experiments/32_habit_and_special.py strict report
"""

import importlib
import sys
from collections import defaultdict

import torch

from lab import device, read
from parts import read_parts, swap_parts

e = importlib.import_module("29_fall_back_to_common")
STRICT = "strict" in sys.argv
SAVED = e.m.SAVED.with_name("habit_strict.pt" if STRICT else "habit_and_special.pt")
LATE, NEAR = "19-22", ["11-14", "15-18"]


def measure():
    saved = torch.load(e.m.SAVED, weights_only=False)
    by_length, log_common = e.new_sentences(saved["ids"], start=9000)
    how_common = log_common.cpu()[saved["answer"]]

    def average(rows):
        ids = saved["ids"][rows].to(device)
        return sum(read_parts(ids[at : at + 32])[1].sum(0) for at in range(0, len(ids), 32)) / len(ids)

    habit = average(how_common <= 3)
    if not STRICT:
        habit = (habit + average(how_common > 4)) / 2
    out = defaultdict(list)
    for some in by_length.values():
        thoughts = torch.cat([read_parts(torch.tensor(some[at : at + 32], device=device))[1] for at in range(0, len(some), 32)])
        special = thoughts - habit
        other = special.roll(1, 0)  # of another sentence, just as long
        for at in range(0, len(some), 32):
            ids = torch.tensor(some[at : at + 32], device=device)
            held, chance = read(ids)
            top = chance.max(-1)
            out["old"].append(top.indices.cpu())
            out["sure"].append(top.values.exp().cpu())
            out["lean before"].append((chance.exp() @ log_common).cpu())
            mine = slice(at, at + len(ids))
            fill = {"nothing": torch.zeros_like(special[mine]), "habit": habit.expand(len(ids), -1, -1), "special": special[mine],
                    "other special": other[mine], "habit + other special": habit + other[mine]}
            for g in [LATE, *NEAR]:
                for f, x in fill.items():
                    if g != LATE and "other" in f:
                        continue
                    now = swap_parts(held, None, x, [], e.GROUPS[g])
                    out[(g, f), "new"].append(now.argmax(-1).cpu())
                    out[(g, f), "kept"].append((now.gather(1, top.indices[:, None])[:, 0] - top.values).exp().clamp(0, 2).cpu())
                    out[(g, f), "lean"].append((now.exp() @ log_common).cpu())
    s = {k: torch.cat(v) for k, v in out.items()}
    s["common"] = log_common.cpu()
    s["alone"] = sum(len(v) == 1 for v in by_length.values())
    torch.save(s, SAVED)


def report():
    s = torch.load(SAVED, weights_only=False)
    common, old = s["common"], s["common"][s["old"]]
    rows = {"rare": old <= 3, "middle": (old > 3) & (old <= 4), "common": old > 4}
    print(f"{len(old)} new sentences: " + ", ".join(f"{k} {v.sum()}" for k, v in rows.items()) + f" (lengths with one sentence: {s['alone']})")
    lean = {v: (s[v, "lean"] - s["lean before"]).mean().item() for v in {k[0] for k in s if isinstance(k, tuple)}}
    print(f"\n{'group':8}{'gives only':24}{'leaning':>8}{'changed':>9}" + "".join(f"{'kept, ' + k:>14}" for k in rows))
    for v in sorted(lean, key=lambda v: (v[0] != LATE, v)):
        print(f"{v[0]:8}{v[1]:24}{lean[v]:+8.2f}{(s[v, 'new'] != s['old']).float().mean():9.0%}" + "".join(f"{s[v, 'kept'][r].mean():14.0%}" for r in rows.values()))

    def differs(title, one, two, who):
        gap = (s[(LATE, one), "kept"] - s[(LATE, two), "kept"])[who if torch.is_tensor(who) else rows[who]]
        g = torch.Generator().manual_seed(0)
        luck = (((torch.randint(0, 2, (1000, len(gap)), generator=g) * 2 - 1) * gap).mean(1).abs() >= gap.mean().abs()).float().mean().item()
        margin = gap[torch.randint(len(gap), (2000, len(gap)), generator=g)].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
        ok = gap.mean().item() >= 0.10 and luck < 0.01
        print(f"{title:58}{100 * gap.mean():+6.1f} points (95% margin {100 * margin[0]:+.0f} to {100 * margin[1]:+.0f}), shuffled {luck:.1%} -> {'TRUE' if ok else 'NOT true'}")
        return ok

    push = {g: lean[g, "habit"] - lean[g, "nothing"] for g in [LATE, *NEAR]}
    one = push[LATE] >= 0.2 and push[LATE] >= 2 * max(push[g] for g in NEAR)
    print(f"\n{'1. habit pulls to common words':58}" + ", ".join(f"{g}: {p:+.2f}" for g, p in push.items()) + f" -> {'TRUE' if one else 'NOT true'}")
    all_true = [one, differs("2. rare answers: special keeps more than habit", "special", "habit", "rare"),
                differs("3. common answers: habit keeps more than special", "habit", "special", "common"),
                differs("4. rare answers: own special more than another's", "special", "other special", "rare")]
    print(f"-> the picture {'HOLDS' if all(all_true) else 'does NOT hold as a whole'}")

    sure, used, pairs = s["sure"], set(), []
    a, b = (rows[k].nonzero()[:, 0] for k in ("rare", "common"))
    away = (sure[a][:, None] - sure[b]).abs()
    for k in away.flatten().argsort(stable=True).tolist():
        x, y = a[k // len(b)].item(), b[k % len(b)].item()
        if away.flatten()[k] > 0.10:
            break
        if x not in used and y not in used:
            used |= {x, y}
            pairs.append((x, y))
    x, y = torch.tensor(pairs).T
    print(f"\nEqually sure: {len(x)} pairs, sure {sure[x].mean():.0%} / {sure[y].mean():.0%} (all: {sure[a].mean():.0%} / {sure[b].mean():.0%})")
    differs("2. rare answers: special keeps more than habit", "special", "habit", x)
    differs("3. common answers: habit keeps more than special", "habit", "special", y)

    print("\nIs the change of roles only in 19-22? Habit minus special, points kept: rare / common")
    for g in [*NEAR, LATE]:
        gap = s[(g, "habit"), "kept"] - s[(g, "special"), "kept"]
        print(f"   {g}: {100 * gap[rows['rare']].mean():+.0f} / {100 * gap[rows['common']].mean():+.0f}")
    print("\nIf the two pieces simply added up, the leaning with special alone would be "
          f"{lean[LATE, 'nothing'] - lean[LATE, 'habit']:+.2f}. Measured: {lean[LATE, 'special']:+.2f}.")


if __name__ == "__main__":
    if "report" not in sys.argv:
        measure()
    report()
