"""Is "Paris" just "France" + "capital"?

36 failed: what exists only for France AND capital together does not carry the
answer. So maybe no special combination is needed. "France" could push up
everything French, "capital" all capitals, and only Paris gets both.

At the last word, at every point between the steps:
    sum = what it holds for F in ANOTHER question
          + the average difference (capital question - that question) over all
            OTHER countries
The sum has never seen F and "capital" together. Early in the calculation a
right answer says little: later steps still see the word F and can do the work.
At the very end nothing comes after it, so there it counts.

Other questions: language (answered with a fact) and river (both AIs just say "the").

Rules, fixed before running, needed in BOTH models:
  1. At the end, the sum from the language question says F's capital >= 50%.
  2. At the end of the language question AND of the river question, F's capital
     has the highest chance of all the capitals in >= 50% of the countries.
     Guessing: 1 in the number of countries.
  3. As 1, from the river question.
  1 and 3 true: a sum is enough. Both <= 10%: it needs a combination. Else: partly.
Also shown: the sum with the difference of only ONE other country, and a push of
the same size in a random direction.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/37_is_paris_a_sum.py
"""

import importlib

import torch

from fingerprint import carry_last
from lab import STAGES, model, tokenizer
from which_model import NAME

first = importlib.import_module("36_where_is_paris")
first.QUESTIONS["river"] = "The largest river in {} is called"
END = 2 * STAGES


def of_others(x):
    """Per country, the average over all other countries."""
    return (x.sum(0) - x) / (len(x) - 1)


def main():
    one_piece = [c for c in first.COUNTRIES if len(tokenizer(" " + c).input_ids) == 1]
    q = {k: first.ask(k, one_piece) for k in first.QUESTIONS}
    cap, lan = q["capital"]["answer"], q["language"]["answer"]
    good = [i for i in range(len(one_piece)) if first.is_name(cap[i]) and first.is_name(lan[i]) and (cap == cap[i]).sum() == 1 and cap[i] != lan[i]]  # as in 36
    q = {k: {a: b[good] for a, b in v.items()} for k, v in q.items()}
    capital, many = q["capital"]["answer"], len(good)
    own = torch.arange(many, device=capital.device)
    spell = lambda x: tokenizer.decode(x).strip()
    say = lambda k, p, h: torch.cat([carry_last(q[k]["held"][i], p, h[i]) for i in own.split(32)])
    print(f"{NAME}: {many} countries. River question, untouched: " + ", ".join(sorted({repr(spell(x)) for x in q['river']['answer']})))

    points = [p for p in range(END + 1) if p >= END - 24 or p % 8 == 0]
    print(f"\n{'':22}{'the sum says the capital, from':^32}{'own capital is the top capital, read':^40}\n{'':22}{'language':>16}{'river':>16}{'in language':>22}{'in river':>16}")
    share = {}
    for p in points:
        for k in ("language", "river"):
            shift = q["capital"]["steps"][:, p] - q[k]["steps"][:, p]
            share[k, p] = (say(k, p, q[k]["steps"][:, p] + of_others(shift)).argmax(-1) == capital).float().mean().item()
            read = model.lm_head(model.model.norm(q[k]["steps"][:, p]))[:, capital]
            share["top", k, p] = (read.argmax(-1) == own).float().mean().item()
        name = "the end" if p == END else f"before {'thinker' if p % 2 else 'lookers'} {p // 2}"
        print(f"   {name:19}{share['language', p]:16.0%}{share['river', p]:16.0%}{share['top', 'language', p]:22.0%}{share['top', 'river', p]:16.0%}")

    print("\nAt the end")
    g = torch.Generator(device=capital.device).manual_seed(0)
    for k in ("language", "river"):
        have = q[k]["steps"][:, END]
        shift = q["capital"]["steps"][:, END] - have
        usual = of_others(shift)
        noise = torch.randn(usual.shape, generator=g, device=usual.device)
        noise *= usual.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
        hit = lambda h: (say(k, END, h).argmax(-1) == capital).float().mean().item()
        one = sum(hit(have + shift.roll(n, 0)) for n in range(1, 11)) / 10
        said = say(k, END, have + usual).argmax(-1)
        print(f"   from {k}: average of others {share[k, END]:.0%}, only one other country {one:.0%}, random push {hit(have + noise):.0%}, no push {hit(have):.0%}")
        print("      not the capital: " + (", ".join(f"{spell(said[i])} for {spell(capital[i])}" for i in own.tolist() if said[i] != capital[i]) or "none"))
    ok = [share["language", END] >= 0.5, min(share["top", k, END] for k in ("language", "river")) >= 0.5, share["river", END] >= 0.5]
    print(f"\n-> {NAME}: " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in enumerate(ok, 1)) + f" (guessing for rule 2: {1 / many:.0%})")


if __name__ == "__main__":
    main()
