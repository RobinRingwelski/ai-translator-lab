"""Two patterns seen in 21, tested on new sentences.

In 21 the handover (the stage from which the last piece is enough) looked later
  1. for repeats: the answer is a word that was already in the text. Only 13 cases.
  2. for answers that depend on more words. Found by searching, so not yet a result.

Rules, fixed before running. New sentences, not used in 21:
  1. repeats are >= 3 stages later than other content words (median). Every repeat
     is paired with a content word that the model was about equally sure of.
  2. answers with 4 or more deciding pieces are >= 3 stages later than with none.
  Both: shuffled labels do that in < 5% of 1000 tries. Also shown with the second
  kind of blank (another sentence's numbers), as a check.

Pattern 2 is partly built in: an answer that survives losing any single word is
sturdier, so it may also survive losing all of them earlier.

Run from the project folder:
    .venv/Scripts/python.exe experiments/22_repeats_and_many_words.py
"""

import importlib
import random

import torch

from blank import handover, kind_of_answer
from lab import device, read, tokenizer

o = importlib.import_module("21_ordinary_sentences")
REPEATS, MOST = 60, 5000

saved = torch.load(o.SAVED, weights_only=False)
used = {tuple(ids) for _, ids in saved["rows"]}
everything = importlib.import_module("08_ordinary_text").sentences()
random.Random(22).shuffle(everything)
fresh = [ids[: o.LENGTH] for _, t in everything[:20000] if "<unk>" not in t and len(ids := tokenizer(t).input_ids) > o.LENGTH]
fresh = [x for x in dict.fromkeys(map(tuple, fresh)) if x not in used][:MOST]

groups, scanned = {"repeat": [], "content": []}, 0
for at in range(0, len(fresh), 64):
    part = fresh[at : at + 64]
    best = read(torch.tensor(part, device=device))[1].max(-1)
    for ids, c, a in zip(part, best.values.exp().tolist(), best.indices.tolist()):
        kind = kind_of_answer(tokenizer.decode(ids), tokenizer.decode(a))
        if c >= o.LEAST and kind in ("repeat", "name", "other word"):
            groups["repeat" if kind == "repeat" else "content"].append((c, ids, tokenizer.decode(a)))
    scanned += len(part)
    if len(groups["repeat"]) >= REPEATS:
        break
repeats, pool, matched = groups["repeat"][:REPEATS], groups["content"], []
for c, *_ in repeats:
    matched.append(pool.pop(min(range(len(pool)), key=lambda i: abs(pool[i][0] - c))))
n = len(repeats)
print(f"{scanned} new sentences read. {n} repeats, each with a content word of about the same certainty "
      f"(average {sum(x[0] for x in repeats) / n:.0%} and {sum(x[0] for x in matched) / n:.0%}).", flush=True)
print("   repeats:       " + ", ".join(x[2].strip() for x in repeats[:12]))
print("   content words: " + ", ".join(x[2].strip() for x in matched[:12]))

ids = torch.tensor([x[1] for x in repeats + matched], device=device)
order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))  # so that "another sentence" is a mix of both
got = o.measure(ids[order.to(device)], *o.averages(ids))
is_repeat, deciding = order < n, (got["words"] <= 0.5).sum(1)
middle = lambda x: x.float().quantile(0.5).item()


def judge(title, h, one, two):
    gap = middle(h[one]) - middle(h[two])
    both, luck = (one | two).nonzero()[:, 0], 0
    for i in range(1000):
        mix = both[torch.randperm(len(both), generator=torch.Generator().manual_seed(i))]
        luck += middle(h[mix[: one.sum()]]) - middle(h[mix[one.sum() :]]) >= 3
    print(f"   {title:34}{middle(h[one]):6.1f} ({one.sum()}) against {middle(h[two]):.1f} ({two.sum()}): {gap:+.1f} stages, shuffled {luck / 1000:.1%} -> {'HOLDS' if gap >= 3 and luck < 50 else 'does not hold'}")


for name, blank in (("average", "average as blank"), ("other", "other sentence as blank")):
    h = handover(got[name])
    print(f"\n{blank}{'' if name == 'average' else ' (check)'}")
    judge("1. repeats / content words", h, is_repeat, ~is_repeat)
    judge("2. 4 or more / no deciding pieces", h, deciding >= 4, deciding == 0)
    same = (deciding >= 1) & (deciding <= 3)
    judge("   1 again, only 1-3 deciding", h, is_repeat & same, ~is_repeat & same)
print(f"\nDeciding pieces, median: repeats {middle(deciding[is_repeat]):.0f}, content words {middle(deciding[~is_repeat]):.0f}")
