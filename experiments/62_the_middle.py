"""Is the middle of the AI really harder to read, cell by cell?

In 59 2 of 32 cells of layers 8-15 had a description that held, against 26 of 64 in the other
layers. We saw that afterwards, so it was a hint. Here it gets one fresh test.

  collect  96 new random cells, seed 62, none that was named, switched off or used as a rival in
           53 to 61 as far as that was saved (about 1% of all cells): 48 from the middle (layers 8-15,
           6 each) and 48 from the outer layers (0-7 and 16-23, 3 each). The code of 59: its texts,
           its rule for the side, its extra sentences for cells that are seldom on, its sheets.
           Also measures every cell (rule 3), before anything is named.
  quiz     as in 59. Both groups are mixed and unmarked, so they get the same helpers. The wrong
           names are drawn from both groups together.
  score    marks them. A cell HOLDS as before: own name >= 13 of 16, and more than the wrong name.

No known cells as controls: the outer cells do that work. Same round, same helpers, and in 59 41% held.
If they fail as well, we do not blame the middle ("BOTH LOW").

Rules, fixed before the first run (Qwen only). Cells too rare to test stay in the count, and count each
time against the conclusion: as holding in the middle, as not holding outside.
  1. The middle is LOWER: the 95% margin of (middle share - outer share) lies below 0.
     With 48 and 48 that takes a gap of about 15 to 20 points; a smaller one will not show.
  2. The middle is LOW: the high end of the margin of its own share is below 25%, so 6 or fewer of 48.
     The line of 59 for "the wrong place to look": at most one in four says something by itself.
  Together:
     1 and 2   REPEATED. Cell by cell is the wrong way to read the middle. Next: mixtures there.
     only 1    HARDER, NOT UNREADABLE. Single cells give a part there too; the hint was too strong.
     only 2    BOTH LOW. The middle gives little, but it is not shown to be special: either this
               round went badly, or the outer layers did better than usual in 59. No claim about the middle.
     neither   NOT REPEATED. What we saw in 59 was, as far as we can tell, luck of the draw or smaller
               than it looked. We take the hint back and do not add up 59 and 62 to save it. That
               does not show that the groups are equal; the margin says how large a gap is still possible.
  3. Is it the middle, or only the kind of cell? Checked if rule 1 is true. Five measures from
     articles A, without helpers:
       seldom      in how many sentences the cell is strongly on (at least half its peak)
       often       at which share of all words it is strongly on (evenly spread cells: high)
       stands out  how far its peak is from its middle, in units of its usual spread (evenly spread: low)
       push        how large the pattern is that it adds at its peak, next to the numbers already there (weak: low)
       two-sided   how far its other side reaches compared with the named side
     For each, and for all five together, every middle cell is compared with the 5 outer cells most like
     it. We DOUBT if the gap among comparable cells is less than half of the full gap, or if more than
     half of the middle cells have fewer than 5 outer cells near them (within 0.15, with all 96 ranked
     from 0 to 1; only per single measure). Then we may still say "harder to read", but not that it is
     about being in the middle: it may be because those cells are weaker, rarer or more spread.
     No doubt does not prove the opposite: there may be a measure we did not think of. And such a
     measure can also be part of what "no describable meaning" looks like, instead of its cause.
Also reported, no rule: wrong names that reach 13 of 16 and the pieces judged right per group; layers 0-7
and 16-23 apart; and how many cells that hold are caught as well by a plain rule ("a number").

What this cannot show: that the middle has no meaning (only: not one we can describe per cell, on its
stronger side); that mixtures will do better; why the middle is different; anything about other AIs.
All helpers are Claude.

Run from the project folder:
    .venv/Scripts/python.exe experiments/62_the_middle.py collect|quiz|score
"""

import importlib.util
import json
import random
import sys
from pathlib import Path

import torch

from cool import rest
from lab import STAGES, device, layers, model
from which_model import ROOT, SAVES

# Our own copy of 59, so that sending its files elsewhere does not touch 59 itself.
_spec = importlib.util.spec_from_file_location("random_cells_for_62", Path(__file__).with_name("59_random_cells.py"))
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
r.PLACE, r.KEY, r.PARTS = SAVES / "cells_62.pt", SAVES / "quiz62_key.json", SAVES / "parts_62"
r.SHEETS, r.BOOKS = SAVES / "sheets_62", SAVES / "quiz_62"
b, MEASURES = r.b, SAVES / "measures_62.pt"

MIDDLE, IN_MIDDLE, OUTSIDE = range(8, 16), 6, 3  # layers, cells per layer
GROUP = 48
LOW, LIKE, NEAR = 0.25, 5, 0.15


def in_middle(cell):
    return cell[0] in MIDDLE


def used():
    """The cells that 53 to 61 named, switched off or used as rivals, as far as saved."""
    load = lambda name: torch.load(SAVES / f"{name}.pt")
    out = {tuple(c[:2]) for q in load("cells")["questions"] for c in q["cells"]}
    out |= set(load("cells_54")["signs"]) | set(load("cells_55")["effects"]) | set(load("cells_57")["signs"])
    s = load("cells_59")
    out |= set(s["cells"]) | set(s["controls"]) | {tuple(c[:2]) for c in load("cells_61")["cells"]} | {(16, 4827), (16, 1411), (19, 1111)}
    for (link, _), rivals in load("chain_60")["chosen"].items():
        out |= {(19 if link in ("link 3", "kept") else 16, c) for c, _ in rivals}
    return out | {(c["layer"], c["cell"]) for c in json.loads((ROOT / "interface" / "dictionary.json").read_text(encoding="utf-8"))}


def draw(old):
    rng, size = random.Random(62), layers[0].mlp.down_proj.in_features
    return [(n, c) for n in range(STAGES) for c in sorted(rng.sample([c for c in range(size) if (n, c) not in old], IN_MIDDLE if n in MIDDLE else OUTSIDE))]


r.known = dict  # no controls
r.draw = lambda _known: (draw(used()), [])


def decide(middle, rare_middle, outer, rare_outer):
    """Rules 1 and 2, and what they say together. Cells too rare to test count against the conclusion."""
    lower = r.difference(middle + rare_middle, GROUP, outer, GROUP)[2] < 0
    low = r.wilson(middle + rare_middle, GROUP)[1] < LOW
    return lower, low, {(True, True): "REPEATED", (True, False): "HARDER, NOT UNREADABLE", (False, True): "BOTH LOW", (False, False): "NOT REPEATED"}[lower, low]


def ranks(values):
    """From 0 (lowest) to 1 (highest); equal values share their rank."""
    n = len(values)
    return [(sum(y < x for y in values) + (sum(y == x for y in values) - 1) / 2) / (n - 1) for x in values]


def comparable(tables, middle, holds):
    """The gap (outer - middle share), the same with only outer cells like the middle ones, and which share of the middle has enough of those.

    tables: per measure the rank of every cell."""
    inner, outer = [i for i, x in enumerate(middle) if x], [i for i, x in enumerate(middle) if not x]
    mean = lambda some: sum(some) / len(some)
    apart = lambda i, o: (sum((t[i] - t[o]) ** 2 for t in tables) / len(tables)) ** 0.5
    here, like, enough = mean([holds[i] for i in inner]), [], []
    for i in inner:
        near = sorted(outer, key=lambda o: apart(i, o))[:LIKE]
        like.append(mean([holds[o] for o in near]))
        enough.append(apart(i, near[-1]) <= NEAR)
    return mean([holds[o] for o in outer]) - here, mean(like) - here, mean(enough)


def doubts(table, middle, holds):
    """Rule 3: the lines to print, and the measures that make us doubt."""
    ranked, lines, doubt = {name: ranks(x) for name, x in table.items()}, [], []
    for name, tables in [*((n, [t]) for n, t in ranked.items()), ("all together", list(ranked.values()))]:
        gap, fair, enough = comparable(tables, middle, holds)
        why = "less than half the gap is left" if fair < gap / 2 else "too few comparable cells" if len(tables) == 1 and enough < 0.5 else ""
        if why:
            doubt.append(name)
        lines.append(f"  {name:13} gap {gap:+.1%}, among comparable cells {fair:+.1%}; {enough:.0%} of the middle has {LIKE} outer cells near{' -> DOUBT: ' + why if why else ''}")
    return lines, doubt


def measures(x, mid, peak, pattern, state):
    """x: the cell over text, turned to its named side. pattern: size of what it adds per unit. state: size of what is already there."""
    if peak <= mid:
        return {"push": 0.0, "often": 0.0, "stands out": 0.0}
    return {"push": (peak - mid) * pattern / state, "often": (x >= mid + (peak - mid) / 2).double().mean().item(), "stands out": (peak - mid) / x.std().item()}


@torch.no_grad()
def state_sizes(rows):
    """Per layer the usual size of the 896 numbers of a word when they come in."""
    sizes = [[] for _ in range(STAGES)]
    for i, row in enumerate(rows):
        held = model.model(torch.tensor([row], device=device), output_hidden_states=True, use_cache=False).hidden_states
        for n in range(STAGES):
            sizes[n].append(held[n][0, 2:].float().norm(dim=-1).cpu())
        if i % 16 == 15:
            rest()
    return [torch.cat(x).median().item() for x in sizes]


def collect():
    r.collect()
    s, rows, out = torch.load(r.PLACE), r.texts()[0][0], {}
    values, _ = r.measured("first_A", rows, s["cells"])  # saved by r.collect, so not calculated again
    states = state_sizes(rows[::15])
    for k, c in enumerate(s["cells"]):
        pattern = layers[c[0]].mlp.down_proj.weight[:, c[1]].detach().float().norm().item()
        out[c] = {"seldom": s["strong_in"][c], "two-sided": s["other"][c], **measures(values[:, k] * s["signs"][c], *s["scales"][c], pattern, states[c[0]])}
    torch.save(out, MEASURES)


def quiz():
    r.quiz()


def score():
    s, table, measured = torch.load(r.PLACE), r.marked(), torch.load(MEASURES)
    cells, show = s["cells"], "{:.1%} (margin {:.1%} to {:.1%})".format
    holds = {c: c in table and table[c]["holds"] for c in cells}
    for c in sorted(cells, key=lambda c: (not in_middle(c), -table[c]["right"] if c in table else 1)):
        v, where = table.get(c), "middle" if in_middle(c) else "outer "
        print(f"{where} {'holds' if holds[c] else '  -  '} {c[0]}/{c[1]:<5} {v['right']:2}/16 (wrong name {v['wrong']:2}, plain rule {v['plain']:2}) {v['name']}" if v else f"{where} rare  {c[0]}/{c[1]}")
    print()
    count = {}
    for title, some in (("Middle (layers 8-15)", [c for c in cells if in_middle(c)]), ("Outer", [c for c in cells if not in_middle(c)]),
                        ("  of these layers 0-7", [c for c in cells if c[0] < 8]), ("  of these layers 16-23", [c for c in cells if c[0] > 15])):
        tested = [table[c] for c in some if c in table]
        hit = sum(holds[c] for c in some)
        count[title[:5]] = count.get(title[:5], (hit, len(some) - len(tested)))
        mean = lambda what: sum(v[what] for v in tested) / max(1, len(tested)) / 16
        print(f"{title}: {hit} of {len(some)} hold, {len(some) - len(tested)} too rare = {show(hit / len(some), *r.wilson(hit, len(some)))}")
        print(f"    pieces right {mean('right'):.1%}, with wrong names {mean('wrong'):.1%}; wrong names that reach 13: {sum(v['wrong'] >= r.LINE for v in tested)}; a plain rule does as well for {sum(v['holds'] and v['plain'] >= r.LINE for v in tested)} that hold")
    (middle, rare), (outer, rare_outer) = count["Middl"], count["Outer"]
    d, low, high = r.difference(middle, GROUP, outer, GROUP)
    lower, small, verdict = decide(middle, rare, outer, rare_outer)
    print(f"\nMiddle minus outer: {d:+.1%} (margin {low:+.1%} to {high:+.1%})")
    print(f"rule 1 (lower) {'true' if lower else 'NOT true'}, rule 2 (low) {'true' if small else 'NOT true'}\n-> {verdict}")
    print("\nThe kind of cell, median of middle | outer:")
    names, group = list(next(iter(measured.values()))), [in_middle(c) for c in cells]
    for name in names:
        half = [torch.tensor([float(measured[c][name]) for c, g in zip(cells, group) if g == kind]).median().item() for kind in (True, False)]
        print(f"  {name:13} {half[0]:.4g} | {half[1]:.4g}")
    lines, doubt = doubts({name: [measured[c][name] for c in cells] for name in names}, group, [holds[c] for c in cells])
    print("\n".join(lines))
    if lower:
        print(f"-> rule 3: {'DOUBT, because of ' + ', '.join(doubt) if doubt else 'no doubt from these measures'}")
    else:
        print("-> rule 3 does not apply: there is no gap to explain")


if __name__ == "__main__":
    {"collect": collect, "quiz": quiz, "score": score}[sys.argv[1]]()
