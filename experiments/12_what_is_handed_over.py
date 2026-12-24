"""Does the word "France" hand over the finished answer, or only the country?

The model reads left to right, so at "France" it already knows the question
("The capital city of" or "The main language of"). We take what it holds at the
country word in one sentence and put it into another sentence.

Into "The capital city of France is called" we put the numbers of:
  same question  = Germany from the capital question. Checks that swapping works.
  mixed          = Germany from the LANGUAGE question. The deciding test:
                     Berlin -> only the country was handed over
                     German -> the finished answer was handed over
  same country   = France from the LANGUAGE question.
                     Paris  -> only the country, French -> the finished answer

"Berlin" etc. are the model's own answers, right or wrong.

Rule, fixed before the first run: look only at stages where "same question"
works at least half of the time. Under "mixed", one outcome must be at least
twice as common as the other. Otherwise the result is "unclear".

Second look, only a hint: turn the numbers at the country word directly into
words. Does the model's own answer for this country score highest among its
answers for all countries? Being readable does not mean it is used.

Run from the project folder:
    .venv/Scripts/python.exe experiments/12_what_is_handed_over.py first      (or: wording, animals)
"""

import random
import sys

import torch

from lab import STAGES, device, model, read, swapped, tokenizer

PAIRS, PER_QUESTION_PAIR = 80, 40
COUNTRIES = ("France Germany Italy Spain Japan China Russia Egypt Poland Greece Sweden Norway Denmark Turkey India Iran "
             "Cuba Peru Austria Ireland Mexico Brazil Portugal Finland Hungary Thailand Vietnam Israel Iraq Chile")
ANIMALS = "dog cat horse cow sheep pig goat lion bear wolf fox duck goose chicken frog bee bird deer rabbit fish spider snake eagle whale"
GROUPS = {
    # The first run used this group with at most 8 cases per pair of questions.
    "first": (COUNTRIES, {
        "capital": "The capital city of {} is called",
        "language": "The main language of {} is called",
        "currency": "The official currency of {} is called",
        "river": "The longest river of {} is called",
        "airline": "The national airline of {} is called",
        "dish": "The national dish of {} is called",
    }),
    # Added after the first run, to see if its result holds. Same rule.
    # A first new wording ("When people talk about the capital of ... they mean")
    # gave no usable cases: the model answered "the" to nearly everything.
    "wording": (COUNTRIES, {
        "capital": "Question: What is the capital of {}? Answer:",
        "language": "Question: What is the language of {}? Answer:",
        "currency": "Question: What is the currency of {}? Answer:",
        "religion": "Question: What is the religion of {}? Answer:",
        "continent": "Question: What is the continent of {}? Answer:",
    }),
    "animals": (ANIMALS, {
        "baby": "The baby of the {} is called a",
        "home": "The home of the {} is called a",
        "sound": "The sound of the {} is called a",
        "meat": "The meat of the {} is called a",
        "group": "The group of the {} is called a",
    }),
}
group = sys.argv[1]
WORDS, QUESTIONS = GROUPS[group]
COUNTRIES = [c for c in WORDS.split() if len(tokenizer(" " + c).input_ids) == 1]

held, answer = {}, {}
for q, text in QUESTIONS.items():
    ids = torch.tensor([tokenizer(text.format(c)).input_ids for c in COUNTRIES], device=device)
    where = (ids != ids[0]).any(0).nonzero()[:, 0].tolist()
    assert len(where) == 1 and len(ids[0]) == len(tokenizer(list(QUESTIONS.values())[0].format(COUNTRIES[0])).input_ids), q
    SPOT = where[0]  # the same place in every question
    held[q], chance = read(ids)
    answer[q] = chance.argmax(-1).tolist()
    print(f"{q:9}" + ", ".join(f"{c}>{tokenizer.decode(a).strip()}" for c, a in zip(COUNTRIES[:14], answer[q])))

# A usable answer is a real word, not a blank or "the".
usable = lambda a: any(ch.isalpha() for ch in tokenizer.decode(a)) and tokenizer.decode(a).strip().lower() not in ("the", "a", "an")
n = range(len(COUNTRIES))
cases = [(q, r, a, b) for q in QUESTIONS for r in QUESTIONS for a in n for b in n if q != r and a != b
         and all(map(usable, four := (answer[q][a], answer[q][b], answer[r][b], answer[r][a]))) and len(set(four)) == 4]
random.Random(0).shuffle(cases)
# Spread evenly over the question pairs, so no single one dominates.
taken, pairs = {}, []
for case in cases:
    if taken.get(case[:2], 0) < PER_QUESTION_PAIR and len(pairs) < PAIRS:
        taken[case[:2]] = taken.get(case[:2], 0) + 1
        pairs.append(case)
print(f"\n{len(cases)} usable cases, {len(pairs)} taken: " + ", ".join(f"{q}<{r} {k}" for (q, r), k in sorted(taken.items())))

if len(pairs) < 20:
    sys.exit("Too few usable cases to say anything.")

base = torch.stack([held[q][a] for q, r, a, b in pairs])
donors = {
    "same question": torch.stack([held[q][b] for q, r, a, b in pairs]),
    "mixed": torch.stack([held[r][b] for q, r, a, b in pairs]),
    "same country": torch.stack([held[r][a] for q, r, a, b in pairs]),
}
column = lambda f: torch.tensor([f(*p) for p in pairs], device=device)
own = column(lambda q, r, a, b: answer[q][a])
country = {"same question": column(lambda q, r, a, b: answer[q][b]), "mixed": column(lambda q, r, a, b: answer[q][b]), "same country": own}
finished = {"mixed": column(lambda q, r, a, b: answer[r][b]), "same country": column(lambda q, r, a, b: answer[r][a])}

print("\nHow often the top answer is ...")
print(f"{'':5}{'same question':^20}{'mixed':^38}{'same country':^26}")
print(f"{'stage':>5}{'other':>10}{'unchanged':>10}{'country':>12}{'finished':>10}{'unchanged':>10}{'else':>6}{'unchanged':>14}{'finished':>12}")
rows = []
for s in range(STAGES):
    top = {k: swapped(base, s, d[:, s], [SPOT]).argmax(-1) for k, d in donors.items()}
    rate = lambda k, target: (top[k] == target).float().mean().item()
    row = [rate("same question", country["same question"]), rate("same question", own),
           rate("mixed", country["mixed"]), rate("mixed", finished["mixed"]), rate("mixed", own),
           rate("same country", own), rate("same country", finished["same country"])]
    rows.append(row)
    print(f"{s:5}{row[0]:10.0%}{row[1]:10.0%}{row[2]:12.0%}{row[3]:10.0%}{row[4]:10.0%}{1 - sum(row[2:5]):6.0%}{row[5]:14.0%}{row[6]:12.0%}")

print("\nThe rule, at stages where 'same question' works at least half of the time:")
for name, stages in [("stages 1-8", range(1, 9)), ("stages 9-16", range(9, 17)), ("stages 17-23", range(17, 24))]:
    ok = [rows[s] for s in stages if rows[s][0] >= 0.5]
    if not ok:
        print(f"  {name}: swapping no longer works here")
        continue
    c, f = (sum(r[i] for r in ok) / len(ok) for i in (2, 3))
    verdict = "only the country" if c >= 2 * f and c > 0 else "the finished answer" if f >= 2 * c and f > 0 else "unclear"
    print(f"  {name} ({len(ok)} stages): country {c:.0%}, finished answer {f:.0%} -> {verdict}")


@torch.no_grad()
def as_words(h):
    return model.lm_head(model.model.norm(h))


print("\nPer pair of questions, all stages where the rule applies: country / finished answer")
use = [s for s in range(1, STAGES) if rows[s][0] >= 0.5]
tops = torch.stack([swapped(base, s, donors["mixed"][:, s], [SPOT]).argmax(-1) for s in use])
for q, r in sorted(taken):
    these = [i for i, p in enumerate(pairs) if p[:2] == (q, r)]
    share = lambda goal: (tops[:, these] == goal[these]).float().mean()
    print(f"  asked {q:9} numbers from {r:9} ({len(these):2} cases): {share(country['mixed']):4.0%} / {share(finished['mixed']):4.0%}")

print("\nSecond look: is the model's own answer readable at the country word?")
print("Share of countries whose own answer scores highest among all countries' answers to that question.")
good = [q for q in QUESTIONS if len({a for a in answer[q] if usable(a)}) >= 8]
print(f"Questions with at least 8 different answers: {', '.join(good) or 'none'}")
if len(good) < 2:
    sys.exit()
print(f"{'stage':>5}{'asked this question':>21}{'asked another one':>19}{'guessing':>10}")
for s in range(0, STAGES, 2):
    asked, other, luck = [], [], []
    for q in good:
        rows_q = [i for i in n if usable(answer[q][i])]
        options = sorted({answer[q][i] for i in rows_q})
        goal = torch.tensor([options.index(answer[q][i]) for i in rows_q], device=device)
        for r in good:
            score = as_words(held[r][rows_q, s, SPOT])[:, options]
            score = score - score.mean(0)  # some words always score high
            (asked if r == q else other).append((score.argmax(1) == goal).float().mean().item())
        luck.append(1 / len(options))
    mean = lambda x: sum(x) / len(x)
    print(f"{s:5}{mean(asked):21.0%}{mean(other):19.0%}{mean(luck):10.0%}")
