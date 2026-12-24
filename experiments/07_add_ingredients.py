"""Do the ingredients found without labels add and subtract like equations?

We solve for the ingredients again (see 06), then push them while it writes.

  1. "German" into English openings
  2. each topic into German openings
  3. each topic with its language part taken out, into German openings
  4. that same topic PLUS "German", into English openings

Tests 3 and 4 were added after seeing test 2 write on topic but in English.
Nothing was tuned for them: one setting, run once. The English word list was
also written after that, so the English column is weaker evidence.

Sizes are the ones that worked for our hand-made recipes in 03 and 05.

Run from the project folder:
    .venv/Scripts/python.exe experiments/07_add_ingredients.py
"""

import torch
from torch.nn.functional import normalize

from equations import INGREDIENTS, SPARSITY, STAGE, amounts, answer_key, labels, solve, topics
from lab import device, language, record, write
from sentences import ENGLISH_OPENINGS, GERMAN_OPENINGS, GIVEAWAYS_ENGLISH, TOPICS, about, plain

(texts, key), _ = answer_key()
x = record(texts)[:, STAGE].cpu()
x = x - x.mean(0)
x = x / x.norm(dim=-1).mean()
parts, _, error = solve(x, INGREDIENTS, SPARSITY)
parts = parts[error.argmin()]  # the best start, chosen without labels
a = amounts(x, parts[None], SPARSITY)[0]


def fits(label):
    """The ingredient that best separates sentences with this label from the rest."""
    has = key[:, labels.index(label)]
    gap = a[has][:, None] - a[~has][None]
    return parts[((gap > 0).float() + (gap == 0).float() / 2).mean((0, 1)).argmax()].to(device)


german = fits("German")
topic = torch.stack([fits(t) for t in topics])
print("Overlap of each topic with 'German' (0 = none, below 0 = leans away from German):")
print("  " + ", ".join(f"{t} {o:.2f}" for t, o in zip(topics, (topic @ german).tolist())))
clean = normalize(topic - (topic @ german)[:, None] * german, dim=-1)

hand = torch.stack([record(v.splitlines())[:, STAGE].mean(0) for v in TOPICS.values()])
topic_size = 4 * (hand - hand.mean(0)).norm(dim=-1).mean()
german_size = (record(plain("German")) - record(plain("English")))[:, STAGE].mean(0).norm()
gen = torch.Generator(device).manual_seed(0)
rand = normalize(torch.randn(8, 896, device=device, generator=gen), dim=-1)


def run(openings, vectors):
    n = len(openings)
    out = write(openings * len(vectors), STAGE, vectors.repeat_interleave(n, 0), 30)
    return [out[i * n : i * n + n] for i in range(len(vectors))]


def table(title, openings, vectors, controls):
    groups = run(openings, torch.cat([vectors, controls]))
    rows = [*zip(topics, groups), ("random (x8)", sum(groups[4:], []))]
    print(f"\n{title}\n  {'':12}{'words about it, in German':^34}{'in English':^34}{'text is German':>16}")
    print(f"  {'pushed':12}" + f"{'':2}" + "".join(f"{t:>8}" for t in topics) + f"{'':2}" + "".join(f"{t:>8}" for t in topics))
    for name, g in rows:
        share = lambda words: "".join(f"{sum(about(t, n, words) for t in g) / len(g):8.0%}" for n in topics)
        print(f"  {name:12}{'':2}{share(None)}{'':2}{share(GIVEAWAYS_ENGLISH)}{sum(language(t) == 'German' for t in g) / len(g):14.0%}")
    return groups[:4]


turned = [sum(language(t) == "German" for t in g) for g in run(ENGLISH_OPENINGS, torch.cat([german[None], rand]) * german_size)]
print(f"\n1. 'German' into 10 English openings: {turned[0]} of 10 turned German. Random: {sum(turned[1:])} of 80")
table("2. Topics as found, into 10 German openings", GERMAN_OPENINGS, topic * topic_size, rand * topic_size)
three = table("3. Topics minus their language part, into 10 German openings", GERMAN_OPENINGS, clean * topic_size, rand * topic_size)
mix = clean * topic_size + german * german_size
four = table("4. Topic + German, into 10 ENGLISH openings", ENGLISH_OPENINGS, mix, rand * mix.norm(dim=-1).mean())
for title, groups, openings in [("3", three, GERMAN_OPENINGS), ("4", four, ENGLISH_OPENINGS)]:
    print(f"\nTest {title}, first 4 texts for each topic:")
    for name, group in zip(topics, groups):
        for o, t in list(zip(openings, group))[:4]:
            print(f"  [{name}] {o} >>> {' '.join(t.split())}")
