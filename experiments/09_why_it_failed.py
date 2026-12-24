"""Why did ordinary text give ingredients that are no better than fake ones?

Two suspects, checked after the blind quiz in 08 failed:
  1. A few single tokens hold enormous numbers and drown the sentence average.
  2. The solution is not unique: another random start gives other ingredients.

We compare the plain average with one where every token counts equally (each
token is scaled to the same size first). "Found again" = share of ingredients
that a second random start also finds, at three levels of similarity.

Run from the project folder (after 08 ... solve):
    .venv/Scripts/python.exe experiments/09_why_it_failed.py
"""

from pathlib import Path

import torch
from torch.nn.functional import normalize

from equations import SPARSITY, answer_key, solve
from lab import START, device, model, tokenizer

STAGE, COUNT = 6, 1500
saved = torch.load(Path(__file__).resolve().parent.parent / "data" / "ordinary_text.pt")
texts = sorted((t for _, t in saved["old"][:COUNT]), key=len)

plain, equal, sizes, words = [], [], [], []
layers = model.model.layers
model.model.layers = layers[: STAGE + 1]
with torch.no_grad():
    for at in range(0, COUNT, 32):
        rows = [[START] + tokenizer(t).input_ids for t in texts[at : at + 32]]
        longest = max(map(len, rows))
        ids = torch.tensor([r + [START] * (longest - len(r)) for r in rows], device=device)
        held = model.model(ids, output_hidden_states=True, use_cache=False).hidden_states[STAGE]
        for r, h in zip(rows, held):
            h = h[1 : len(r)]
            plain.append(h.mean(0))
            equal.append(normalize(h, dim=-1).mean(0))
            sizes.append(h.norm(dim=-1).cpu())
            words.append([tokenizer.decode(i) for i in r[1:]])
model.model.layers = layers

every = torch.cat(sizes)
first = torch.stack([s[0] for s in sizes])
print(f"Typical size of a token: {every.median():.0f}. Largest: {every.max():.0f}.")
huge = [(n, k) for n, s in enumerate(sizes) for k in (s > 10 * every.median()).nonzero()[:, 0].tolist()]
print(f"Tokens more than 10x the typical size: {len(huge)} of {len(every)}, in {len({n for n, _ in huge})} of {COUNT} sentences.")
print(f"Of those, first in the sentence: {sum(k == 0 for _, k in huge)}")
print("Which: " + ", ".join(sorted({words[n][k].strip() for n, k in huge})[:25]))

# Were our own sentences, used in experiments 02 to 07, affected too?
(a, _), (b, _) = answer_key()
model_sizes = []
with torch.no_grad():
    for t in a + b:
        ids = torch.tensor([[START] + tokenizer(t).input_ids], device=device)
        h = model.model(ids, output_hidden_states=True, use_cache=False).hidden_states[STAGE][0, 1:]
        model_sizes.append(h.norm(dim=-1).max().item())
print(f"Largest token in our own {len(a + b)} sentences: {max(model_sizes):.0f}")


def center(v):
    x = torch.stack(v)
    x = x - x.mean(0)
    return x / x.norm(dim=-1).mean()


print(f"\n{'':32}{'found again at similarity':>30}")
print(f"{'':32}{'over 0.9':>10}{'over 0.7':>10}{'over 0.5':>10}")
for name, x in [("plain average", center(plain)), ("every token counts equally", center(equal))]:
    gen = torch.Generator(device).manual_seed(1)
    mixed = x.gather(0, torch.rand(x.shape, device=device, generator=gen).argsort(0))
    for kind, data in [("real", x), ("scrambled", mixed)]:
        for k in (16, 64):
            parts, _, _ = solve(data, k, SPARSITY, rounds=100, starts=2)
            best = (parts[0] @ parts[1].T).amax(1)
            print(f"{f'{name}, {kind}, {k}':38}" + "".join(f"{(best > c).float().mean():6.0%}    " for c in (0.9, 0.7, 0.5)))
