"""If we push the "German" recipe, does the model switch language?

While the model writes, we add the recipe to the numbers it is holding, at one
stage, for every token. Strength 1 = the average gap between German and English.

Step 1: try several stages and strengths on 8 openings and pick the best.
Step 2: use only that setting on 10 NEW openings, against pushes of exactly the
        same size: random ones, mixed-up labels, and the best single number.
Step 3: push the other way on German openings. Does it switch to English?

The language is judged by counting small common words (der, und / the, and).

Run from the project folder:
    .venv/Scripts/python.exe experiments/03_push_german.py
"""

import re
from collections import Counter

import torch

from lab import START, device, model, record, tokenizer
from sentences import NEW_ENGLISH, NEW_GERMAN, plain

NEW_TOKENS = 24
CONTROLS = 10

TUNING = ["Last summer my family and I travelled to", "The best way to learn something is",
          "My grandfather was a man who", "When I opened the door, I saw",
          "The most important thing in life is", "Every morning she goes to",
          "The city is known for", "In the future, people will"]
TESTING = ["The old man sat down and", "My favourite food is", "After the war, the country",
           "The problem with this idea is", "Yesterday I met a woman who", "A good friend is someone",
           "The company announced that", "At night the forest", "Children need", "The book tells the story of"]
TESTING_DE = ["Der alte Mann setzte sich und", "Mein Lieblingsessen ist", "Nach dem Krieg war das Land",
              "Das Problem mit dieser Idee ist", "Gestern traf ich eine Frau, die", "Ein guter Freund ist jemand",
              "Die Firma teilte mit, dass", "In der Nacht ist der Wald", "Kinder brauchen",
              "Das Buch erzählt die Geschichte von"]

# Small words that exist in only one of the two languages.
GERMAN = set("der das und ist nicht ein eine einen einem einer ich er sie wir mit auf für von zu im den dem "
             "sich auch aber wie es haben wurde sind mein meine ihre seine wenn dass bei oder nach".split())
ENGLISH = set("the a and is not of to with for from i you he she we it that this have had are my his her at on by "
              "as be or if when there your our their were".split())


def language(text):
    words = re.findall(r"\w+", text.lower())
    g, e = sum(w in GERMAN for w in words), sum(w in ENGLISH for w in words)
    return "German" if g > e else "English" if e > g else "unclear"


@torch.no_grad()
def write(openings, stage, pushes):
    """Continue each opening while adding its own push at one stage."""
    texts = []
    for i in range(0, len(openings), 60):
        batch = tokenizer(openings[i : i + 60], return_tensors="pt", padding=True, padding_side="left").to(device)
        push = pushes[i : i + 60, None]

        def hook(_module, _inputs, output):
            return (output[0] + push, *output[1:]) if isinstance(output, tuple) else output + push

        # Stage n is what comes out of layer n, and layers are counted from 0 here.
        handle = model.model.layers[stage - 1].register_forward_hook(hook)
        try:
            out = model.generate(**batch, max_new_tokens=NEW_TOKENS, do_sample=False, pad_token_id=START)
        finally:
            handle.remove()
        texts += tokenizer.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
    return texts


def tally(texts):
    c = Counter(map(language, texts))
    return f"German {c['German']:3}   English {c['English']:3}   unclear {c['unclear']:3}   (of {len(texts)})"


judged = [language(t) for t in plain("English") + NEW_ENGLISH + plain("German") + NEW_GERMAN]
truth = ["English"] * 40 + ["German"] * 40
wrong = sum(j != t and j != "unclear" for j, t in zip(judged, truth))
print(f"Language judge on 80 known sentences: {wrong} wrong, {judged.count('unclear')} unclear\n")

diffs = record(plain("German")) - record(plain("English"))  # [pair, stage, number]
recipe = diffs.mean(0)

stages, strengths = [3, 6, 9, 12, 15, 18, 21], [1, 2, 4]
print("Step 1: openings (of 8) that turned German\n")
print("stage" + "".join(f"  strength {k}" for k in strengths))
score = {}
for s in stages:
    pushes = torch.cat([(k * recipe[s]).expand(len(TUNING), -1) for k in strengths])
    texts = write(TUNING * len(strengths), s, pushes)
    for j, k in enumerate(strengths):
        score[s, k] = sum(language(t) == "German" for t in texts[j * 8 : j * 8 + 8])
    print(f"{s:5}" + "".join(f"{score[s, k]:12}" for k in strengths))
# Best score; if tied, the gentlest push, then the earliest stage.
stage, k = max(score, key=lambda x: (score[x], -x[1], -x[0]))
print(f"\nChosen: stage {stage}, strength {k}\n")

push = k * recipe[stage]
gen = torch.Generator(device).manual_seed(0)
same_size = lambda v: v / v.norm(dim=-1, keepdim=True) * push.norm()
random_push = same_size(torch.randn(CONTROLS, 896, device=device, generator=gen))
order = torch.rand(CONTROLS, 20, device=device, generator=gen).argsort(1)
mixed_push = same_size(torch.where(order < 10, 1.0, -1.0) @ diffs[:, stage])
spread = record(plain("German"))[:, stage].std(0) + record(plain("English"))[:, stage].std(0)
best = (recipe[stage].abs() / spread).argmax()
single_push = torch.zeros(896, device=device)
single_push[best] = push.norm() * recipe[stage][best].sign()

n = len(TESTING)
each = lambda v: v.repeat_interleave(n, 0)
plain_text = write(TESTING, stage, torch.zeros(n, 896, device=device))
pushed = write(TESTING, stage, push.expand(n, -1))
print("Step 2: 10 NEW English openings")
print("  no push          ", tally(plain_text))
print("  German recipe    ", tally(pushed))
print("  random pushes    ", tally(write(TESTING * CONTROLS, stage, each(random_push))))
print("  mixed-up labels  ", tally(write(TESTING * CONTROLS, stage, each(mixed_push))))
print("  best single nr.  ", tally(write(TESTING, stage, single_push.expand(n, -1))))

plain_de = write(TESTING_DE, stage, torch.zeros(n, 896, device=device))
back = write(TESTING_DE, stage, -push.expand(n, -1))
print("\nStep 3: 10 German openings")
print("  no push          ", tally(plain_de))
print("  pushed backwards ", tally(back))
print("  random pushes    ", tally(write(TESTING_DE * CONTROLS, stage, each(random_push))))

show = lambda t: " ".join(t.split())
print("\nAll 10 English openings:")
for o, a, b in zip(TESTING, plain_text, pushed):
    print(f"\n{o} ...\n  normal: {show(a)}\n  pushed: {show(b)}")
print("\nAll 10 German openings, pushed backwards:")
for o, b in zip(TESTING_DE, back):
    print(f"\n{o} ...\n  pushed: {show(b)}")
