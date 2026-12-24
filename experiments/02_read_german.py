"""Is there a combination of numbers that means "this is German"?

Finding it, separately at each stage: average the numbers over 20 German
sentences, average them over the same 20 sentences in English, and subtract.
What is left is one recipe: how much each of the 896 numbers counts.

Testing it on 20 NEW pairs: score = numbers x recipe, added up. Above the
halfway point (set by the first 20 pairs) means "German".

Compared with:
  - random recipes: could any combination have done this?
  - mixed-up labels: the same method, but with half of the pairs swapped, so
    there is no real German-vs-English difference left to find
  - the best single number: do we need a combination at all?

Run from the project folder:
    .venv/Scripts/python.exe experiments/02_read_german.py
"""

import torch

from lab import device, record
from sentences import NEW_ENGLISH, NEW_GERMAN, plain

RANDOM = 1000
gen = torch.Generator(device).manual_seed(0)

en, de = record(plain("English")), record(plain("German"))
new_en, new_de = record(NEW_ENGLISH), record(NEW_GERMAN)
others = {lang: record(plain(lang)) for lang in ["Danish", "French", "Spanish", "Chinese"]}


def accuracy(recipes, s):
    """Share of the 40 new sentences each recipe gets right. recipes: [n, 896]"""
    low, high = (en[:, s] @ recipes.T).mean(0), (de[:, s] @ recipes.T).mean(0)
    middle, sign = (low + high) / 2, (high - low).sign()
    right_de = ((new_de[:, s] @ recipes.T - middle) * sign > 0).float()
    right_en = ((new_en[:, s] @ recipes.T - middle) * sign < 0).float()
    return torch.cat([right_de, right_en]).mean(0)


print("Correct on 40 NEW sentences (guessing = 50%)\n")
print(f"{'stage':>5}{'our recipe':>12}{'random: typical':>17}{'random: top 5%':>16}{'mixed labels':>14}{'best single':>13}")
for s in range(en.shape[1]):
    diff = de[:, s] - en[:, s]  # [pair, 896]
    ours = accuracy(diff.mean(0, keepdim=True), s).item()
    rand = accuracy(torch.randn(RANDOM, 896, device=device, generator=gen), s)
    # Swap exactly 10 of the 20 pairs, so real language cancels out.
    order = torch.rand(200, 20, device=device, generator=gen).argsort(1)
    mixed = accuracy(torch.where(order < 10, 1.0, -1.0) @ diff / 20, s)
    # Pick the single number that best separates the FIRST sentences, then test it.
    gap = diff.mean(0).abs() / (de[:, s].std(0) + en[:, s].std(0))
    single = accuracy(torch.eye(896, device=device)[gap.argmax()][None], s).item()
    print(
        f"{s:5}{ours:12.0%}{rand.median().item():17.0%}{rand.quantile(0.95).item():16.0%}"
        f"{mixed.median().item():14.0%}{single:13.0%}"
    )

print("\nIs it 'German', or just 'not English'? Where each language lands,")
print("on a scale where English = 0 and German = 1 (set by the first 20 pairs):\n")
print(f"{'stage':>5}{'new English':>13}{'new German':>12}" + "".join(f"{k:>9}" for k in others))
for s in range(0, en.shape[1], 3):
    recipe = (de[:, s] - en[:, s]).mean(0)
    low, high = (en[:, s] @ recipe).mean(), (de[:, s] @ recipe).mean()
    place = lambda x: (((x[:, s] @ recipe).mean() - low) / (high - low)).item()
    print(f"{s:5}{place(new_en):13.2f}{place(new_de):12.2f}" + "".join(f"{place(v):9.2f}" for v in others.values()))
