"""A closer look after 37, without rules: does "Paris" already sit at the word "France"?

In 37 the own capital became the top capital in one step of the LOOKERS, also when
we asked for the language or the river. Lookers only fetch. So what they bring
must already be at the country word. From which stage? And is it perhaps already
in the AI's word list, before any calculation?

  read    the numbers at the country word, read straight as words: is the own
          capital the top capital? (A poor reading: it only shows what lies
          open. "No" does not mean it is absent.)
  copy    is it enough to copy the word? We give the last word the average of the
          OTHER countries in the capital question, plus the country's own entry
          in the word list (minus the average entry). Strength: the best of
          several, so this is generous. Compared with the country's part from
          the river question, at strengths chosen in the same generous way.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/38_a_look_at_the_country_word.py
"""

import importlib

import torch

from fingerprint import carry_last
from lab import STAGES, model, tokenizer
from which_model import NAME

first = importlib.import_module("36_where_is_paris")
first.QUESTIONS["river"] = "The largest river in {} is called"

one_piece = [c for c in first.COUNTRIES if len(tokenizer(" " + c).input_ids) == 1]
q = {k: first.ask(k, one_piece) for k in first.QUESTIONS}
cap, lan = q["capital"]["answer"], q["language"]["answer"]
good = [i for i in range(len(one_piece)) if first.is_name(cap[i]) and first.is_name(lan[i]) and (cap == cap[i]).sum() == 1 and cap[i] != lan[i]]
capital, names = cap[good], torch.tensor([tokenizer(" " + one_piece[i]).input_ids[0] for i in good], device=cap.device)
own = torch.arange(len(good), device=cap.device)
table = model.lm_head.weight.detach()


def top(numbers, words):
    """In how many countries is its own word (of these) the highest?"""
    score = numbers @ table[words].T
    raw = (score.argmax(-1) == own).float().mean().item()
    # Without what every country has, and without what every word has: only what fits together.
    pure = score - score.mean(0) - score.mean(1, keepdim=True)
    return raw, (pure.argmax(-1) == own).float().mean().item()


norm = lambda x: model.model.norm(x)
print(f"{NAME}, {len(good)} countries, guessing {1 / len(good):.0%}. Own capital the top capital (after taking away what is the same for all)")
raw, pure = top(table[names], capital)
print(f"   word list alone, before any calculation: {raw:.0%} ({pure:.0%})")
with torch.no_grad():
    print(f"   {'stage':8}{'at the country word: capital q.':>34}{'language q.':>16}{'river q.':>16}{'at the last word: capital q.':>32}{'river q.':>16}")
    for s in range(STAGES):
        line = f"   {s:<8}"
        for k, where, w in (("capital", 0, 34), ("language", 0, 16), ("river", 0, 16), ("capital", 1, 32), ("river", 1, 16)):
            held = q[k]["held"][good]
            at = held.shape[2] - (1 if where else 3)  # "... X is called"
            r, p = top(norm(held[:, s, at]), capital)
            line += f"{f'{r:.0%} ({p:.0%})':>{w}}"
        print(line)

print("\nThe last word gets: average of the others in the capital question + the country's part. Says the own capital (best strength)")
others = lambda x: (x.sum(0) - x) / (len(x) - 1)
c, r = q["capital"], q["river"]
entry = table[names]
for point in (2 * STAGES - 12, 2 * STAGES - 8, 2 * STAGES - 6, 2 * STAGES - 5, 2 * STAGES - 4, 2 * STAGES - 2, 2 * STAGES):
    base = others(c["steps"][good, point])
    river = r["steps"][good, point]
    river = river - others(river)
    size = river.norm(dim=-1, keepdim=True)
    copy = entry - others(entry)
    copy = copy / copy.norm(dim=-1, keepdim=True) * size
    line = f"   {'the end' if point == 2 * STAGES else f'before lookers {point // 2}' if point % 2 == 0 else f'before thinker {point // 2}':20}"
    for name, part in (("copied word", copy), ("part from the river question", river)):
        hits = {k: (carry_last(c["held"][good], point, base + k * part).argmax(-1) == capital).float().mean().item() for k in (0, 0.5, 1, 1.5, 2, 3, 4)}
        best = max(hits, key=hits.get)
        line += f"   {name}: {hits[best]:.0%} (strength {best}; at 1: {hits[1]:.0%}; at 0: {hits[0]:.0%})"
    print(line)
print(f"   graphics memory at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
