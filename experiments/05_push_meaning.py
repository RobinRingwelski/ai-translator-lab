"""Does a topic taken from ENGLISH work inside GERMAN writing?

If the model keeps meaning in a form that both languages share, a topic recipe
made only from English sentences should change what it writes about in German,
while the text stays German.

Topic recipe: average over 8 English sentences about the topic, minus the
average over all topics.

Step 1: choose a stage and strength on 4 German openings.
Step 2: use only that setting on 10 NEW openings. Count which topic's words
        turn up. The other topics and random pushes are the comparison.

Run from the project folder:
    .venv/Scripts/python.exe experiments/05_push_meaning.py
"""

import torch
from torch.nn.functional import normalize

from lab import device, language, record, write

TOPICS = {
    "war": """The soldiers attacked the village at dawn.
The army lost many men in the battle.
Bombs fell on the city all night.
The general ordered his troops to retreat.
The enemy crossed the border with tanks.
Thousands were killed in the fighting.
The war lasted for six years.
The soldier carried his weapon through the mud.""",
    "food": """She baked fresh bread with butter.
We ate soup and cheese for lunch.
The cook fried the onions in a pan.
This cake tastes sweet and delicious.
He put the vegetables and meat on the plate.
Dinner was rice with chicken.
They ordered pizza and salad at the restaurant.
The recipe needs eggs, milk and sugar.""",
    "music": """The orchestra played a symphony.
She sings in a choir every week.
He plays the guitar in a band.
The concert began with a slow melody.
The pianist practised the piece for hours.
Everyone danced to the song.
The violin sounded sad and beautiful.
The singer recorded a new album.""",
    "sea": """The ship sailed across the ocean.
Waves crashed against the rocks.
The fishermen pulled their nets into the boat.
Dolphins swam next to the ship.
The captain saw an island on the horizon.
We walked along the beach to the harbour.
The water was deep, blue and salty.
The sailors feared the storm at sea.""",
}
# Pieces of German words that give the topic away.
GIVEAWAYS = {
    "war": "krieg soldat armee schlacht bombe feind truppe waffe kämpf angriff angegriffen general panzer getötet militär".split(),
    "food": "essen brot butter suppe käse kuchen fleisch gemüse koch reis huhn pizza salat rezept milch zucker lecker geschmack schmeck küche speise restaurant gegessen mahlzeit".split(),
    "music": "musik lied sing sang gitarre konzert melodie klavier tanz violine geige orchester chor band album spielte oper".split(),
    "sea": "meer schiff boot welle insel strand hafen fisch ozean see kapitän segel küste wasser matrose".split(),
}
TUNING = ["Gestern Abend haben wir", "Meine Schwester erzählte mir von", "In diesem Buch geht es um", "Am Anfang gab es"]
TESTING = ["Der alte Mann erinnerte sich an", "Als ich jung war,", "Das Wichtigste an diesem Tag war", "Sie dachte lange über",
           "Vor vielen Jahren gab es", "Mein Freund spricht immer von", "Im Fernsehen sahen wir", "Auf dem Bild sieht man",
           "Der Lehrer erklärte den Kindern", "Plötzlich hörten wir"]
TOKENS = 30
names = list(TOPICS)

found = torch.stack([record(t.splitlines()).mean(0) for t in TOPICS.values()])  # [topic, stage, number]
recipes = found - found.mean(0)


def about(text, topic):
    """Is this German text about the topic? Whole words for short, risky pieces."""
    words = "".join(c if c.isalpha() else " " for c in text.lower()).split()
    return any(w == g if len(g) <= 4 else g in w for w in words for g in GIVEAWAYS[topic])


def run(openings, stage, vectors):
    """Continue every opening under every push: a list of texts per push."""
    n = len(openings)
    texts = write(openings * len(vectors), stage, vectors.repeat_interleave(n, 0), TOKENS)
    return [texts[i * n : i * n + n] for i in range(len(vectors))]


print("Step 1: 4 openings x 4 topics. On topic AND still German (of 16)\n")
strengths = [2, 4, 8]
print("stage" + "".join(f"  strength {k}" for k in strengths))
score = {}
for s in [6, 9, 12, 15]:
    out = run(TUNING, s, torch.cat([k * recipes[:, s] for k in strengths]))
    for j, k in enumerate(strengths):
        score[s, k] = sum(about(t, n) and language(t) == "German" for i, n in enumerate(names) for t in out[j * 4 + i])
    print(f"{s:5}" + "".join(f"{score[s, k]:12}" for k in strengths))
stage, k = max(score, key=lambda x: (score[x], -x[1], -x[0]))
print(f"\nChosen: stage {stage}, strength {k}\n")

push = k * recipes[:, stage]
gen = torch.Generator(device).manual_seed(0)
rand = normalize(torch.randn(8, 896, device=device, generator=gen), dim=-1) * push.norm(dim=-1).mean()
texts = run(TESTING, stage, torch.cat([torch.zeros(1, 896, device=device), push]))
random_texts = sum(run(TESTING, stage, rand), [])

print("Step 2: 10 NEW German openings. Share of texts with words about ...\n")
print(f"{'pushed topic':14}" + "".join(f"{n:>8}" for n in names) + f"{'still German':>15}")
for label, group in [("nothing", texts[0])] + list(zip(names, texts[1:])) + [("random (x8)", random_texts)]:
    cells = "".join(f"{sum(about(t, n) for t in group) / len(group):8.0%}" for n in names)
    print(f"{label:14}{cells}{sum(language(t) == 'German' for t in group) / len(group):15.0%}")

print("\nEverything it wrote under each push:")
for label, group in zip(["nothing"] + names, texts):
    print(f"\n== {label}")
    for o, t in zip(TESTING, group):
        print(f"  {o} >>> {' '.join(t.split())}")
