"""A closer look after 49, without rules: does the translator read the topic instead?

49 failed: the reading is not what the AI says next. But the readings looked
like what the sentence is about. Checked with the rest of the Wikipedia article,
which the AI has not seen:
  in the sentence   at least one of the 10 words stands in the sentence so far
  in the article    of the words read that do NOT stand in the sentence (4
                    letters or more), how many stand elsewhere in its article?
Compared: the same words in the article of another sentence, about as long, and
the words read from 3 random other lookers.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/50_does_it_read_the_topic.py
"""

import importlib
import random
import re
from collections import defaultdict

import torch

from lab import STAGES, tokenizer
from parts import HEADS
from which_model import NAME

m = importlib.import_module("49_test_the_translator")


def words_of(text):
    return set(re.findall(r"[^\W\d_]{4,}", text.lower()))


def main():
    other, s, _ = m.load()
    texts, starts = defaultdict(list), defaultdict(list)
    for article, t in importlib.import_module("08_ordinary_text").sentences():
        texts[article].append(t)
        starts[t[:25]].append((article, t))
    seen, rest = [], []
    for row in s["rows"]:
        so_far = tokenizer.decode(row)
        found = [(a, t) for a, t in starts[so_far[:25]] if t.startswith(so_far)]
        seen.append(words_of(so_far))
        # Everything else in the article, and the part of this sentence that was cut off
        rest.append(words_of(" ".join(x for x in texts[found[0][0]] if x != found[0][1]) + " " + found[0][1][len(so_far):]) if found else None)
    have = [i for i, r in enumerate(rest) if r]
    order = sorted(have, key=lambda i: len(rest[i]))
    stranger = {i: order[(k + 25) % len(order)] for k, i in enumerate(order)}  # another article, about as long
    usual = other["looks"].mean(0)
    rng = random.Random(0)
    pool = [(n, h) for n in range(STAGES // 2, STAGES) for h in range(HEADS) if (n, h) not in m.LOOKERS[NAME]]
    print(f"{NAME}: {len(have)} sentences with their article\n{'':34}{'in the sentence':>17}{'(other sentence)':>18}{'new words read':>16}{'in its article':>16}{'in another article':>20}")

    def show(name, lookers):
        score = m.reading(m.brings(s["looks"], usual, lookers))
        limit = m.reading(m.brings(other["looks"], usual, lookers)).max(-1).values.quantile(0.75)
        strong = (score.max(-1).values >= limit).tolist()
        read = [set.union(set(), *(words_of(tokenizer.decode(x)) for x in row)) for row in score.topk(m.TOP).indices.tolist()]
        out = []
        for only in (False, True):
            some = [i for i in have if rest[stranger[i]] is not rest[i] and (strong[i] or not only)]
            new = [(i, w) for i in some for w in read[i] if w not in seen[i]]
            out.append((sum(bool(read[i] & seen[i]) for i in some) / len(some), sum(bool(read[i] & seen[stranger[i]]) for i in some) / len(some), len(new),
                        sum(w in rest[i] for i, w in new) / len(new), sum(w in rest[stranger[i]] for i, w in new) / len(new)))
        if name:
            for label, (a, b, c, d, e) in zip((name, "   strongest quarter"), out):
                print(f"{label:34}{a:17.0%}{b:18.1%}{c:16}{d:16.1%}{e:20.1%}")
        return out

    show("the translator", m.LOOKERS[NAME])
    luck = torch.tensor([show(None, rng.sample(pool, 3)) for _ in range(6)]).mean(0).tolist()
    for label, (a, b, c, d, e) in zip(("3 random lookers (average of 6)", "   strongest quarter"), luck):
        print(f"{label:34}{a:17.0%}{b:18.1%}{c:16.0f}{d:16.1%}{e:20.1%}")


if __name__ == "__main__":
    main()
