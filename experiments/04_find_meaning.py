"""If we remove the language, is what is left the meaning?

Removing the language: subtract each language's own average, taken from the
first 20 pairs. The difference between those two averages is our German recipe.

Test 1, matching. Take a new sentence. Among the other 39 new sentences, 20 in
the other language and 19 in its own, which is closest? Correct = its
translation. Guessing gets 1 in 39.

Test 2, trick sentences. "The dog bites the man" and "The man bites the dog"
have the same words. Does the German version side with the right one? And if
German puts the object first ("Den Mann beißt der Hund"), does the model follow
the meaning or the word order? Guessing gets 8 of 16.

Test 3, just ask. Does the model itself know who bites whom? If it does not,
we cannot expect to find it inside.

Compared with matching by letters alone, removing a random direction instead,
and the same kind of model before any training.

Run from the project folder:
    .venv/Scripts/python.exe experiments/04_find_meaning.py
"""

from collections import Counter

import torch
from torch.nn.functional import cosine_similarity, normalize
from transformers import AutoConfig, AutoModelForCausalLM

from lab import MODEL, START, device, model, record, tokenizer
from sentences import ROLES, NEW_ENGLISH, NEW_GERMAN, plain, roles

gen = torch.Generator(device).manual_seed(0)
torch.manual_seed(0)
untrained = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(MODEL), dtype=torch.float32).eval()  # on the CPU


def hits(en, de):
    """Share of sentences whose nearest neighbour is their translation. [n, 896] each"""
    x = normalize(torch.cat([en, de]), dim=-1)
    near = (x @ x.T).fill_diagonal_(-9).argmax(1)
    n = len(en)
    return (near == (torch.arange(2 * n, device=x.device) + n) % (2 * n)).float().mean().item()


def matching(how, net=None):
    """For every stage: hits with the language left in, removed, and a random removal."""
    a, b = record(plain("English"), how, net), record(plain("German"), how, net)
    en, de = record(NEW_ENGLISH, how, net), record(NEW_GERMAN, how, net)
    rows = []
    for s in range(a.shape[1]):
        mid_en, mid_de = a[:, s].mean(0), b[:, s].mean(0)
        both, gap = (mid_en + mid_de) / 2, mid_de - mid_en
        rand = normalize(torch.randn(20, 896, device=device, generator=gen), dim=-1) * gap.norm()
        left_in = hits(en[:, s] - both, de[:, s] - both)
        removed = hits(en[:, s] - mid_en, de[:, s] - mid_de)
        random = sum(hits(en[:, s] - both + r / 2, de[:, s] - both - r / 2) for r in rand) / len(rand)
        # Same score on the FIRST pairs, used only to choose a stage.
        choose = hits(a[:, s] - mid_en, b[:, s] - mid_de)
        rows.append((left_in, removed, random, choose))
    return rows


def letters(text):
    t = f" {text.lower()} "
    return Counter(t[i : i + 3] for i in range(len(t) - 2))


def letter_hits():
    """The same matching using only spelling: which 3-letter pieces are shared."""
    bags = [letters(t) for t in NEW_ENGLISH + NEW_GERMAN]
    keys = {k: i for i, k in enumerate(sorted(set().union(*bags)))}
    x = torch.zeros(40, len(keys))
    for i, bag in enumerate(bags):
        for k, c in bag.items():
            x[i, keys[k]] = c
    return hits(x[:20], x[20:]), hits(x[:20] - x[:20].mean(0), x[20:] - x[20:].mean(0))


print("Test 1: does a new sentence land next to its translation? (guessing = 3%)\n")
raw, centred = letter_hits()
print(f"By letters alone, no AI: {raw:.0%}, with the average removed: {centred:.0%}\n")
avg, last, blank = matching("average"), matching("last"), matching("average", untrained)
print(f"{'':5}{'averaged over the sentence':^44}{'last token only':^30}")
print(f"{'stage':>5}{'left in':>9}{'removed':>9}{'random':>9}{'untrained':>11}{'':6}{'left in':>12}{'removed':>9}")
for s, (x, y, z) in enumerate(zip(avg, last, blank)):
    print(f"{s:5}{x[0]:9.0%}{x[1]:9.0%}{x[2]:9.0%}{z[1]:11.0%}{'':6}{y[0]:12.0%}{y[1]:9.0%}")
for name, rows in [("averaged", avg), ("last token", last)]:
    s = max(range(len(rows)), key=lambda i: rows[i][3])
    print(f"Stage chosen on the FIRST pairs, {name}: stage {s} -> {rows[s][1]:.0%} on the new ones")

print("\nTest 2: who does what to whom? Right out of 16 (guessing = 8, 13+ is hard to get by luck)")
print("  normal  = Der Hund beißt den Mann    flipped = Den Mann beißt der Hund")
print("  For flipped: high = follows the meaning, low = follows the word order\n")
english, german, flipped = roles()


def swaps(pairs, how, net=None):
    """The change in the numbers when the two roles swap: [item, stage, number]"""
    x = record([t for p in pairs for t in p], how, net)
    return x[0::2] - x[1::2]


print(f"{'':5}{'averaged':^18}{'last token':^20}{'untrained, last':^20}")
print(f"{'stage':>5}{'normal':>9}{'flipped':>9}{'normal':>11}{'flipped':>9}{'normal':>11}{'flipped':>9}")
columns = []
for how, net in [("average", None), ("last", None), ("last", untrained)]:
    e, g, f = (swaps(p, how, net) for p in (english, german, flipped))
    columns += [(cosine_similarity(e, x, dim=-1) > 0).sum(0).tolist() for x in (g, f)]
for s, c in enumerate(zip(*columns)):
    print(f"{s:5}{c[0]:9}{c[1]:9}{c[2]:11}{c[3]:9}{c[4]:11}{c[5]:9}")


@torch.no_grad()
def lean(text, question, a, b):
    """How much more the model expects the answer a than the answer b."""
    score = []
    for name in (a, b):
        start = tokenizer(f"{text} {question}").input_ids
        full = start + tokenizer(" " + name).input_ids
        logp = model(torch.tensor([[START] + full], device=device)).logits[0, :-1].log_softmax(-1)
        score.append(sum(logp[i, full[i]].item() for i in range(len(start), len(full))))
    return score[0] - score[1]


print("\nTest 3: ask the model who does it. Right out of 16 (guessing = 8)")
right = Counter()
for line, e, g, f in zip(ROLES.splitlines(), english, german, flipped):
    a, b, does, der_a, _, der_b, _, tut = line.split("|")
    ask_en = f"Question: Who {does} someone? Answer: The"
    ask_de = f"Frage: Wer {tut} jemanden? Antwort: Der"
    noun_a, noun_b = der_a.split()[1], der_b.split()[1]
    # Right if swapping the roles moves the answer the right way.
    right["English"] += lean(e[0], ask_en, a, b) > lean(e[1], ask_en, a, b)
    right["German, normal"] += lean(g[0], ask_de, noun_a, noun_b) > lean(g[1], ask_de, noun_a, noun_b)
    right["German, flipped"] += lean(f[0], ask_de, noun_a, noun_b) > lean(f[1], ask_de, noun_a, noun_b)
for name, n in right.items():
    print(f"  {name:16} {n:2}")
