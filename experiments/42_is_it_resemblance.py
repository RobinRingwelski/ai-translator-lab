"""A closer look after 41, without rules: is a fact partly just resemblance in the word list?

In the word list (the numbers a word has before any calculation, and by which
answers are read at the end) France lies close to Paris. If the question pushes up
"some capital" and the last word also holds "France", then Paris could win with
nobody looking anything up. Opposites could not work like that.

  near   for how many words is its own answer the nearest of all answers of that
         kind in the word list? Luck is 1 in the number of words.
  sum    the very end: the average of the OTHER words in the fact question + the
         word itself from the word list. At its normal size, and at the best of
         several sizes. Compared: the entry of a random other word, whose OWN
         answer we then count (that must be about 0).
  says   what comes out in 41 with the own part from the repeat question.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/42_is_it_resemblance.py
"""

import importlib
from collections import Counter

import torch

from fingerprint import replace_thinkers
from lab import STAGES, device, model, tokenizer
from which_model import NAME

s = importlib.import_module("41_the_last_step")
others, share = s.others, s.share
OLD = "The capital city of {} is called"


@torch.no_grad()
def main():
    table, first = model.lm_head.weight, s.LATE[NAME]
    print(NAME)
    print(f"{'':10}{'near':>7}{'luck':>6} |{'sum: normal size':>18}{'best size':>16}{'other word':>12} | {'from the repeat, late thinkers average: what it says'}")
    for kind in s.KINDS:
        words, f, r = s.usable(kind)
        w = torch.tensor([tokenizer(" " + x).input_ids[0] for x in words], device=device)
        a = f["answer"]
        entry, reply = table[w] - others(table[w]), table[a] - others(table[a])
        cos = torch.nn.functional.normalize(entry, dim=-1) @ torch.nn.functional.normalize(reply, dim=-1).T
        near = (cos.argmax(-1) == torch.arange(len(w), device=device)).float().mean().item()
        end = s.before_thinker(f, STAGES - 1) + f["thoughts"][:, -1]
        usual = others(end)
        size = (end - usual).norm(dim=-1, keepdim=True)
        push = torch.nn.functional.normalize(entry, dim=-1) * size
        says = lambda h: model.lm_head(model.model.norm(h))
        hits = {k: share(says(usual + k * push), a) for k in (0.5, 1, 1.5, 2, 3)}
        best = max(hits, key=hits.get)
        wrong = share(says(usual + best * push.roll(1, 0)), a)
        h, own = s.before_thinker(f, first), s.before_thinker(r, first)
        own = torch.nn.functional.normalize(own - others(own), dim=-1) * (h - others(h)).norm(dim=-1, keepdim=True)
        out = s.finish(others(h) + own, first, others(f["fetched"]), others(f["thoughts"])).argmax(-1)
        kinds = Counter("the answer" if o == x else "the word itself" if o == y else "another answer of this kind" if o in a else "something else" for o, x, y in zip(out.tolist(), a.tolist(), w.tolist()))
        print(f"{kind:10}{near:7.0%}{1 / len(w):6.0%} |{hits[1]:18.0%}{f'{hits[best]:.0%} (x{best})':>16}{wrong:12.0%} | " + ", ".join(f"{k} {v / len(w):.0%}" for k, v in kinds.most_common()))

    print("\nWording: capitals still right when the late thinkers lose their own part (same countries)")
    words, new, _ = s.usable("capital")
    late = list(range(first, STAGES))
    for name, question in (("old wording", OLD), ("two examples in front, old question", "The capital city of India is called Delhi. The capital city of Canada is called Ottawa. " + OLD), ("new wording", s.KINDS["capital"][0]), ("new question without examples", "The capital of {} is")):
        q = s.ask(question, words)
        same = (q["answer"] == new["answer"])
        lost = replace_thinkers(q["held"], others(q["thoughts"]).transpose(0, 1), late)
        ok = (lost.argmax(-1) == q["answer"])[same].float().mean().item()
        print(f"   {name:38} same answer as in 41 {same.float().mean().item():.0%}, sure {q['sure'][same].mean().item():.0%}, still right {ok:.0%}")


if __name__ == "__main__":
    main()
