"""Where inside the model is its answer decided?

Two sentences that differ in one word, A and B. While the model reads A, we
replace what it holds at one place and one stage with what it held there for B.
Then we look at its chances for the next word.

We never ask what is correct. "A's answer" and "B's answer" are simply what the
model itself found most likely for each sentence.

Shift: 0% = still answers as for A, 100% = answers as for B.
       Careful: just moving away from A's answer already counts for a part.
Took over: how often B's answer became the most likely word. This one is strict.

Places:
  word    = the one word that differs
  between = the words after it, except the last
  last    = the last word, where the next word gets predicted
Comparisons, both at "word" and at "last":
  random  = a random change of the same size
  third   = the numbers from an unrelated third sentence C. It should not push
            the model towards B in particular.

Pairs are split into two halves. The second half shows if the map holds.

Run from the project folder, about 20 seconds per family, then the summary:
    .venv/Scripts/python.exe experiments/11_where_is_it_decided.py capital opposite kind
    .venv/Scripts/python.exe experiments/11_where_is_it_decided.py feeling place
    .venv/Scripts/python.exe experiments/11_where_is_it_decided.py summary
"""

import random
import sys
from pathlib import Path

import torch
from torch.nn.functional import normalize

from lab import device, model, tokenizer

DATA = Path(__file__).resolve().parent.parent / "data"

PAIRS = 40
FAMILIES = {
    "capital": ("The capital city of {} is called", "France Germany Italy Spain Japan China Russia Egypt Poland Greece Sweden Norway Denmark Turkey India Iran Cuba Peru Austria Ireland"),
    "opposite": ("The opposite of the word {} is the word", "hot big old fast good light happy rich strong early high open hard long wet full clean loud young true"),
    "kind": ("Everybody knows that a {} is a kind of", "dog rose hammer piano shark apple car chair eagle shirt carrot snake sword boat potato violin horse cake bee tree"),
    "feeling": ("The man was very {} that day because he", "sad happy tired angry hungry rich sick proud afraid busy lonely nervous drunk lucky late quiet cold bored excited poor"),
    "place": ("When they arrived at the {} they saw a", "beach farm hospital airport church school castle restaurant zoo station forest museum prison hotel lake market bank library harbor theater"),
}
layers = model.model.layers
STAGES = len(layers)  # stage n = what goes into layer n+1, so 0 is the plain input


@torch.no_grad()
def read(ids):
    """What the model holds: [sentence, stage, token, number], and its chances (as logs)."""
    out = model(ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    return torch.stack(out.hidden_states[:STAGES], 1), out.logits[:, -1].log_softmax(-1)


@torch.no_grad()
def carry_on(held, stage):
    """Continue the calculation from what is held at a stage: [sentence, token, number] -> chances."""
    model.model.layers = layers[stage:]
    try:
        return model(inputs_embeds=held, use_cache=False, logits_to_keep=1).logits[:, -1].log_softmax(-1)
    finally:
        model.model.layers = layers


def swapped(held, stage, replacement, positions):
    """The chances after replacing the tokens at these positions, at one stage."""
    new = held[:, stage].clone()
    new[:, positions] = replacement[:, positions]
    return carry_on(new, stage)


chosen = [f for f in FAMILIES if f in sys.argv[1:]]
worst = 0.0
for family in chosen:
    template, words = FAMILIES[family]
    gen = torch.Generator(device).manual_seed(0)
    rng = random.Random(0)
    # Only words that are a single token, so the sentences line up exactly.
    words = [w for w in words.split() if len(tokenizer(" " + w).input_ids) == 1]
    ids = torch.tensor([tokenizer(template.format(w)).input_ids for w in words], device=device)
    spot = (ids != ids[0]).any(0).nonzero()[0].item()
    held, chance = read(ids)
    # Carrying on from any stage without a swap must give the same chances.
    worst = max(worst, *((carry_on(held[:, s], s).exp() - chance.exp()).abs().max().item() for s in (0, 9, 23)))
    answer = chance.argmax(-1)
    said = [tokenizer.decode(a) for a in answer]
    print(f"\n=== {template.format('...')}")
    print("What it says: " + ", ".join(f"{w} >{s!r}" for w, s in zip(words, said)))

    options = [(a, b) for a in range(len(words)) for b in range(len(words)) if answer[a] != answer[b]]
    pairs = rng.sample(options, min(PAIRS, len(options)))
    if len(pairs) < 10:
        print("Too few sentences with different answers. Skipped.")
        continue
    thirds = [rng.choice([c for c in range(len(words)) if c not in p and answer[c] != answer[p[1]]] or [p[0]]) for p in pairs]
    a, b = (torch.tensor(x, device=device) for x in zip(*pairs))
    c = torch.tensor(thirds, device=device)
    row = torch.arange(len(pairs), device=device)
    lean = lambda lp: lp[row, answer[b]] - lp[row, answer[a]]  # towards B's answer, away from A's
    start, end = lean(chance[a]), lean(chance[b])

    places = {"word": [spot], "between": list(range(spot + 1, ids.shape[1] - 1)), "last": [ids.shape[1] - 1]}
    results = {}
    for stage in range(STAGES):
        for place, positions in places.items():
            mine, other = held[a, stage], held[b, stage]
            change = other - mine
            noise = normalize(torch.randn(change.shape, device=device, generator=gen), dim=-1) * change.norm(dim=-1, keepdim=True)
            sources = {"": other}
            if place != "between" and stage % 2 == 0:
                sources |= {" random": mine + noise, " third": held[c, stage]}
            for kind, source in sources.items():
                lp = swapped(held[a], stage, source, positions)
                results[place + kind, stage] = ((lean(lp) - start) / (end - start), lp.argmax(-1) == answer[b])
    DATA.mkdir(exist_ok=True)
    torch.save({k: (x.cpu(), y.cpu()) for k, (x, y) in results.items()}, DATA / f"decided_{family}.pt")

    half = len(pairs) // 2
    pct = lambda x: f"{x.median().item():.0%}"
    print(f"{len(pairs)} pairs. Typical shift towards B's answer (first half / second half of the pairs)")
    print(f"{'stage':>5}{'word':>14}{'between':>14}{'last':>14}{'took over: word, between, last':>34}")
    for s in range(0, STAGES, 2):
        cells = "".join(f"{pct(results[p, s][0][:half]) + ' / ' + pct(results[p, s][0][half:]):>14}" for p in places)
        took = ", ".join(f"{results[p, s][1].float().mean():.0%}" for p in places)
        print(f"{s:5}{cells}{took:>34}")

if chosen:
    print(f"\nCheck: carrying on without a swap changes a chance by at most {worst:.1e}")
if "summary" not in sys.argv:
    sys.exit()

found = [torch.load(f) for f in sorted(DATA.glob("decided_*.pt"))]
print(f"=== {len(found)} families together: typical shift, with the comparisons")
names = ["word", "word random", "word third", "between", "last", "last random", "last third"]
for title, part, step in [("", 0, 2), ("How often B's answer took over:", 1, 2)]:
    print(title)
    print(f"{'stage':>5}" + "".join(f"{n:>13}" for n in names))
    for s in range(0, STAGES, step):
        cells = [torch.cat([r[n, s][part].float() for r in found]) for n in names]
        print(f"{s:5}" + "".join(f"{(c.mean() if part else c.median()):13.0%}" for c in cells))
print("\nThe handover, stage by stage (typical shift):")
for s in range(14, STAGES):
    print(f"{s:5}" + "".join(f"  {n} {torch.cat([r[n, s][0] for r in found]).median():5.0%}" for n in ("word", "last")))

print("\nPer family: the first stage where 'word' falls under 50%, and where 'last' passes 50% (middle pair, middle half of the pairs)")
for file, r in zip(sorted(DATA.glob("decided_*.pt")), found):
    word, between, last = (torch.stack([r[n, s][0] for s in range(STAGES)]) for n in ("word", "between", "last"))
    drop, rise = (word < 0.5).float().argmax(0).float(), (last > 0.5).float().argmax(0).float()
    span = lambda x: f"{x.median():.0f} ({x.quantile(0.25):.0f}-{x.quantile(0.75):.0f})"
    print(f"  {file.stem[8:]:9} word {span(drop):>11}   last {span(rise):>11}   most typical shift through 'between': {between.median(1).values.max():.0%}")

template, words = "The capital city of {} is called", ["France", "Germany"]
ids = torch.tensor([tokenizer(template.format(w)).input_ids for w in words], device=device)
held, chance = read(ids)
spot = (ids[0] != ids[1]).nonzero()[0].item()
places = {"word": [spot], "last": [ids.shape[1] - 1]}
f, g = words.index("France"), words.index("Germany")
show = lambda lp: ", ".join(f"{tokenizer.decode(i)!r} {p:.0%}" for p, i in zip(*(x.tolist() for x in lp.exp().topk(4))))
print(f"\n=== One example: France, with numbers from Germany\n  France, untouched:  {show(chance[f])}\n  Germany, untouched: {show(chance[g])}")
for place in ("word", "last"):
    for s in (2, 8, 14, 18, 20, 22):
        print(f"  swap at {place:4} stage {s:2}:  {show(swapped(held[f : f + 1], s, held[g : g + 1, s], places[place])[0])}")
