"""Do the late thinkers at the last word really turn a word into its fact?

40 suggested it for capitals, afterwards and without a rule. Now with rules, with
four new kinds of facts (language, opposite, past tense, plural), another wording,
and a comparison: REPEATING the same words. There nothing has to be turned into
anything. If taking work away from the late thinkers simply breaks every answer,
repeating breaks as well.

Late thinkers, taken over from 40 and not chosen again: 21-23 in Qwen, 26-31 in
SmolLM2. Own part = minus the average of the other words in the same question.
Used are words whose answer is a real word, not the word itself, and given only once.

Rules, fixed before running, needed in BOTH models:
  1. Needed: the late thinkers lose their own part. In EVERY kind of fact <= 50%
     stay right, while without that of as many thinkers just before them on
     average >= 75% do.
  2. Not just broken: under the same treatment >= 75% of the repeats (the same
     words) stay right on average, and >= 30 points more than of the facts.
  3. Enough: the last word gets nothing of its own any more after the lookers of
     the first late layer (later lookers give the average). With the thinkers
     working, on average >= 50% are right. With their average instead: at most
     half of that, or the answer was there already.
  4. From the bare word: as 3, but with the own part the last word has in the
     REPEAT question, in the size of the fact question. There it only had to say
     "France". >= 50% right with the thinkers, at most half of that without.
1 and 2 say the thinkers are needed to turn it. 3 and 4 say they can do it.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/41_the_last_step.py
"""

import importlib

import torch

from fingerprint import last_word_only, replace_thinkers
from lab import LEAD, STAGES, device, layers, model, read, swapped, tokenizer
from parts import read_parts
from which_model import NAME

COUNTRIES = importlib.import_module("36_where_is_paris").COUNTRIES
ADJECTIVES = """hot old fast high good early long happy strong dark hard young heavy wet open full clean left up in day
 black male true first loud sweet thick wide deep safe cheap alive love war peace success victory winter north east front top
 inside buy win push give""".split()
VERBS = """go see take give make write run eat come know think buy bring teach find speak break drive fall fly grow hold keep leave
 lose meet pay say sell send sing sit sleep stand swim tell wear win begin choose draw drink feel fight forget""".split()
NOUNS = """man woman child foot mouse goose person wolf knife leaf life wife half city baby lady party story country family company
 army enemy thief shelf hero potato box church bus""".split()
KINDS = {  # the question about the fact, the same with repeating, the words
    "capital": ("The capital of India is Delhi. The capital of Canada is Ottawa. The capital of {} is", "The word after India is India. The word after Canada is Canada. The word after {} is", COUNTRIES),
    "language": ("The language of India is Hindi. The language of England is English. The language of {} is", "The word after India is India. The word after Canada is Canada. The word after {} is", COUNTRIES),
    "opposite": ("The opposite of small is big. The opposite of poor is rich. The opposite of {} is", "The word after small is small. The word after poor is poor. The word after {} is", ADJECTIVES),
    "past": ("The past tense of start is started. The past tense of catch is caught. The past tense of {} is", "The word after start is start. The word after catch is catch. The word after {} is", VERBS),
    "plural": ("The plural of dog is dogs. The plural of tooth is teeth. The plural of {} is", "The word after dog is dog. The word after tooth is tooth. The word after {} is", NOUNS),
}
LATE = {"Qwen2.5-0.5B": 21, "SmolLM2-360M": 26}
WORD = -2  # "... France is"


def others(x):
    return (x.sum(0) - x) / (len(x) - 1)


def share(chance, answer):
    return (chance.argmax(-1) == answer).float().mean().item()


def ask(question, words):
    ids = torch.tensor([LEAD + tokenizer(question.format(w)).input_ids for w in words], device=device)
    held, chance = read(ids)
    looks, thoughts = read_parts(ids)
    fetched = torch.stack([looks[:, n].flatten(1) @ layers[n].self_attn.o_proj.weight.T for n in range(STAGES)], 1).detach()
    return {"held": held, "fetched": fetched, "thoughts": thoughts, "answer": chance.argmax(-1), "sure": chance.max(-1).values.exp()}


@torch.no_grad()
def finish(h, start, fetched, thoughts=None):
    """From what the last word holds before the thinker of layer `start` to the chances.

    Later lookers give `fetched`, whatever the word holds: [word, layer, number].
    Thinkers work for themselves, or give `thoughts` (of the same shape).
    """
    for n in range(start, STAGES):
        if n > start:
            h = h + fetched[:, n]
        h = h + (layers[n].mlp(layers[n].post_attention_layernorm(h)) if thoughts is None else thoughts[:, n])
    return model.lm_head(model.model.norm(h)).log_softmax(-1)


def before_thinker(q, n):
    return q["held"][:, n, -1] + q["fetched"][:, n]


def usable(kind, question=None, kinds=KINDS):
    """The words we can use, with everything measured on the fact (or on another wording of it) and on the repeating."""
    fact, repeat, words = kinds[kind]
    fact = question or fact
    words = [w for w in words if len(tokenizer(" " + w).input_ids) == 1]
    f, r = ask(fact, words), ask(repeat, words)
    said = [tokenizer.decode(x) for x in f["answer"]]
    again = [tokenizer.decode(x) for x in r["answer"]]
    good = [i for i, w in enumerate(words) if said[i][:1] == " " and said[i][1:].isalpha() and said[i] != " " + w and said.count(said[i]) == 1 and again[i] == " " + w]
    return [words[i] for i in good], *({k: v[good] for k, v in q.items()} for q in (f, r))


def main():
    first = LATE[NAME]
    late, before = list(range(first, STAGES)), list(range(2 * first - STAGES, first))
    print(f"{NAME}: late thinkers {late[0]}-{late[-1]}, just before them {before[0]}-{before[-1]}\n")
    print(f"{'':10}{'words':>6}{'sure of':>9}{'sure of':>9} |{'needed: fact right without the own part of':^44}|{'repeat right without':^22}|{'enough: from the fact':^24}|{'from the repeat':^24}| {'swapping the':>13}")
    print(f"{'':10}{'':>6}{'fact':>9}{'repeat':>9} |{'late':>16}{'just before':>28}|{'late':>12}{'before':>10}|{'thinkers':>12}{'without':>12}|{'thinkers':>12}{'without':>12}| {'word works to':>13}")
    rows = []
    for kind in KINDS:
        words, f, r = usable(kind)
        lose = lambda q, which: share(replace_thinkers(q["held"], others(q["thoughts"]).transpose(0, 1), which), q["answer"])
        h = before_thinker(f, first)
        usual, away = others(h), others(f["fetched"])
        plain = others(f["thoughts"])
        own_r = before_thinker(r, first)
        own_r = own_r - others(own_r)
        own_r = own_r / own_r.norm(dim=-1, keepdim=True) * (h - usual).norm(dim=-1, keepdim=True)
        row = [lose(f, late), lose(f, before), lose(r, late), lose(r, before)]
        row += [share(finish(x, first, away, t), f["answer"]) for x in (h, usual + own_r) for t in (None, plain)]
        works = [s for s in range(STAGES) if share(swapped(f["held"], s, f["held"][:, s].roll(1, 0), [WORD]), f["answer"].roll(1)) >= 0.5]
        rows.append(row)
        print(f"{kind:10}{len(words):6}{f['sure'].mean().item():9.0%}{r['sure'].mean().item():9.0%} |{row[0]:16.0%}{row[1]:28.0%}|{row[2]:12.0%}{row[3]:10.0%}|{row[4]:12.0%}{row[5]:12.0%}|{row[6]:12.0%}{row[7]:12.0%}| {'stage ' + str(max(works)):>13}")
    x = torch.tensor(rows)
    m = x.mean(0).tolist()
    print(f"{'average':10}{'':24} |{m[0]:16.0%}{m[1]:28.0%}|{m[2]:12.0%}{m[3]:10.0%}|{m[4]:12.0%}{m[5]:12.0%}|{m[6]:12.0%}{m[7]:12.0%}|")
    ok = [x[:, 0].max().item() <= 0.5 and m[1] >= 0.75, m[2] >= 0.75 and m[2] >= m[0] + 0.3, m[4] >= 0.5 and m[5] <= m[4] / 2, m[6] >= 0.5 and m[7] <= m[6] / 2]
    print(f"\n-> {NAME}: " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok, 1)))


if __name__ == "__main__":
    main()
