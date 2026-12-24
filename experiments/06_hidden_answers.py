"""Can the maths find "German" and "food" by itself, without being told?

The theory: what the model holds is a sum of ingredients,
    numbers = amount1 x ingredient1 + amount2 x ingredient2 + ...
Both the amounts and the ingredients are unknown. We solve for both by looking
only at the numbers from 104 mixed sentences. No labels are used.

Two rules make a useful answer possible: amounts are never negative, and a
sentence should need only a few ingredients. We take turns: fix the ingredients
and solve for the amounts, then fix the amounts and solve for the ingredients.

Then we open the answer key. For each label we pick the ingredient that fits it
best on those 104 sentences, and test it on 104 NEW ones.
Score = how often a sentence WITH the label has more of the ingredient than one
without it. Guessing = 50%.

Compared with:
  - scrambled: ingredients solved from scrambled numbers
  - untrained: the same recipe on a model that never learned anything
  - words: the same recipe on which 3-letter pieces occur, without any AI

Settings were fixed before the first run: stage 6, 8 ingredients, sparsity 0.05.

Run from the project folder:
    .venv/Scripts/python.exe experiments/06_hidden_answers.py
"""

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from equations import INGREDIENTS, SPARSITY, STAGE, STARTS, amounts, answer_key, labels, solve, topics
from lab import MODEL, record, tokenizer

def score(a, key):
    """[start, ingredient, label]: how often 'with label' has more than 'without'. Ties count half."""
    out = []
    for j in range(key.shape[1]):
        yes, no = a[:, key[:, j]], a[:, ~key[:, j]]
        gap = yes[:, :, None] - no[:, None]
        out.append(((gap > 0).float() + (gap == 0).float() / 2).mean((1, 2)))
    return torch.stack(out, -1)


def experiment(x, new, k=INGREDIENTS, sparsity=SPARSITY, scramble=False):
    """Solve on x without labels, then open the key. Returns scores on the NEW sentences."""
    mid = x.mean(0)
    size = (x - mid).norm(dim=-1).mean()
    x, new = (x - mid) / size, (new - mid) / size
    train = x
    if scramble:  # shuffle every number between sentences, each on its own
        gen = torch.Generator().manual_seed(1)
        train = x.gather(0, torch.rand(x.shape, generator=gen).argsort(0))
    parts, _, error = solve(train, k, sparsity)
    old_a, new_a = amounts(x, parts, sparsity), amounts(new, parts, sparsity)
    pick = score(old_a, key).argmax(1)  # [start, label]
    result = score(new_a, new_key).gather(1, pick[:, None])[:, 0]
    rebuilt = 1 - ((new - new_a @ parts) ** 2).sum((1, 2)) / (new**2).sum()
    return dict(result=result, rebuilt=rebuilt, parts=parts, pick=pick, best=error.argmin().item(), new_a=new_a)


def pieces(texts, known=None):
    bags = [[f" {t.lower()} "[i : i + 3] for i in range(len(t))] for t in texts]
    known = known or {p: i for i, p in enumerate(sorted({p for b in bags for p in b}))}
    x = torch.zeros(len(texts), len(known))
    for i, bag in enumerate(bags):
        for p in bag:
            if p in known:
                x[i, known[p]] += 1 / len(bag)
    return x, known


(texts, key), (new_texts, new_key) = answer_key()
x, new = record(texts)[:, STAGE].cpu(), record(new_texts)[:, STAGE].cpu()
torch.manual_seed(0)
blank = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(MODEL), dtype=torch.float32).eval()
blank_x, blank_new = (record(t, net=blank)[:, STAGE].cpu() for t in (texts, new_texts))
word_x, known = pieces(texts)
word_new, _ = pieces(new_texts, known)

real = experiment(x, new)
runs = {
    "our ingredients": real,
    "scrambled": experiment(x, new, scramble=True),
    "untrained": experiment(blank_x, blank_new),
    "words, no AI": experiment(word_x, word_new),
}
print(f"{len(texts)} sentences to solve, {len(new_texts)} NEW ones to test. Guessing = 50%.")
print(f"Average over {STARTS} random starts, with the worst start in brackets.\n")
print(f"{'':16}" + "".join(f"{n:>12}" for n in labels) + f"{'rebuilt':>10}")
for name, r in runs.items():
    cells = "".join(f"{f'{m:.0%} ({w:.0%})':>12}" for m, w in zip(r["result"].mean(0), r["result"].amin(0)))
    print(f"{name:16}{cells}{r['rebuilt'].mean():10.0%}")

print("\nDoes it depend on our settings? Average over languages / over topics:")
print(f"{'ingredients':>13}" + "".join(f"{f'sparsity {s}':>16}" for s in (0.02, 0.05, 0.15)))
for k in (4, 8, 16):
    cells = [experiment(x, new, k, s)["result"].mean(0) for s in (0.02, 0.05, 0.15)]
    print(f"{k:13}" + "".join(f"{f'{c[:2].mean():.0%} / {c[2:].mean():.0%}':>16}" for c in cells))

b = real["best"]  # the start with the lowest error, chosen without the answer key
a, pick, parts = real["new_a"][b], real["pick"][b], real["parts"][b]
length = torch.tensor([len(tokenizer(t).input_ids) for t in new_texts]).float()
print("\nWhat each ingredient responds to: average amount x100 in the NEW sentences")
groups = [(la, t) for la in ("English", "German") for t in topics + [None]]
print("   " + "".join(f"{f'{la[:2]} {t or chr(45)}':>10}" for la, t in groups) + f"{'length':>9}   picked for")
for i in range(INGREDIENTS):
    row = ""
    for la, t in groups:
        m = new_key[:, labels.index(la)] & (new_key[:, labels.index(t)] if t else ~new_key[:, 2:].any(1))
        row += f"{100 * a[m, i].mean():10.0f}"
    link = torch.corrcoef(torch.stack([a[:, i], length]))[0, 1].nan_to_num()
    print(f"{i + 1:2} {row}{link:9.2f}   {', '.join(n for n, p in zip(labels, pick) if p == i)}")
