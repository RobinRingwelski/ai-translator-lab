"""When does the country word have ready what is needed for "Paris", and when is it fetched?

In "The capital city of France is called" the word France is worked on in every
layer. Its OWN PART = what it holds minus the average of the other countries.

  Ready    from stage s on the own part stays as it is. What all countries share
           develops normally. The own part does get the size it normally has at
           each later stage, so that it cannot fail just by being too weak.
           Right = still the answer of the untouched model.
  Fetched  at stage s we swap the country word for that of another country, and
           everything runs on from there. Once the answer no longer changes
           along, the words after it have what they need.

Known beforehand, so no finding: freezing at the last stage changes nothing, and
swapping at stage 0 gives the other country's answer.

Rules, fixed before running, needed in BOTH models:
  1. Something is prepared: with the own part of stage 0 (the bare word) at most
     50% are right.
  2. It is ready before it is fetched: "ready" (the first stage from which on
     always >= 80% are right) lies at least 3 stages before the last stage where
     swapping gives the other capital in >= 50%.
  3. It is prepared whatever the question: with the own part the word has in the
     RIVER question, at all stages, >= 50% of the capitals are right, and at
     least 20 points more than with the bare word.
  4. The last word gets it straight from the country word: if only the last word
     sees another country there (at all stages), it says the other capital in >=
     50%, and at least twice as often as when it sees the other sentence's "is".
If 1 fails nothing needs to be prepared, and 2 and 3 say nothing.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/39_trace_it_back.py
"""

import importlib

import torch

from fingerprint import carry_last
from lab import STAGES, hold_word, swapped, tokenizer
from which_model import NAME

first = importlib.import_module("36_where_is_paris")
first.QUESTIONS["river"] = "The largest river in {} is called"
COUNTRY, IS = -3, -2  # "... France is called"


def others(x):
    """Per country, the average over all other countries."""
    return (x.sum(0) - x) / (len(x) - 1)


def frozen(word, stage, resize=True):
    """word: [country, stage, number]. The same, but from this stage on the own part no longer changes."""
    usual = others(word)
    own = word - usual
    kept = own[:, [stage]].expand(-1, STAGES - stage, -1)
    if resize:
        kept = kept * own[:, stage:].norm(dim=-1, keepdim=True) / kept.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.cat([word[:, :stage], usual[:, stage:] + kept], 1)


def usable():
    """Per question what 36 gives, for the countries that 36 used."""
    one_piece = [c for c in first.COUNTRIES if len(tokenizer(" " + c).input_ids) == 1]
    q = {k: first.ask(k, one_piece) for k in first.QUESTIONS}
    cap, lan = q["capital"]["answer"], q["language"]["answer"]
    good = [i for i in range(len(one_piece)) if first.is_name(cap[i]) and first.is_name(lan[i]) and (cap == cap[i]).sum() == 1 and cap[i] != lan[i]]
    return {k: {a: b[good] for a, b in v.items()} for k, v in q.items()}


def share(chance, answer):
    return (chance.argmax(-1) == answer).float().mean().item()


def main():
    q = usable()
    held, answer = q["capital"]["held"], q["capital"]["answer"]
    many = len(answer)
    word = {k: v["held"][:, :, COUNTRY] for k, v in q.items()}
    shifts = range(1, 7)  # every country is swapped with 6 others
    print(f"{NAME}: {many} countries, {many * len(shifts)} swaps")

    ready, plain, language, fetched, stays = [], [], [], [], []
    lan = q["language"]
    for s in range(STAGES):
        ready.append(share(hold_word(held, COUNTRY, frozen(word["capital"], s), s), answer))
        plain.append(share(hold_word(held, COUNTRY, frozen(word["capital"], s, False), s), answer))
        language.append(share(hold_word(lan["held"], COUNTRY, frozen(word["language"], s), s), lan["answer"]))
        after = [swapped(held, s, held[:, s].roll(k, 0), [COUNTRY]) for k in shifts]
        fetched.append(sum(share(c, answer.roll(k)) for k, c in zip(shifts, after)) / len(shifts))
        stays.append(sum(share(c, answer) for c in after) / len(shifts))
    print(f"\n{'':8}{'own part frozen from here on, right:':^48}{'country swapped here:':^32}\n{'stage':8}{'capital':>14}{'(not resized)':>16}{'language':>14}{'other capital':>20}{'own capital':>14}")
    for s in range(STAGES):
        print(f"{s:<8}{ready[s]:14.0%}{plain[s]:16.0%}{language[s]:14.0%}{fetched[s]:20.0%}{stays[s]:14.0%}")

    usual = others(word["capital"])
    none = share(hold_word(held, COUNTRY, usual), answer)
    using = {k: share(hold_word(held, COUNTRY, usual + word[k] - others(word[k])), answer) for k in ("river", "language")}

    def view(position):
        """Only the last word sees the other sentence's word at this position."""
        hits = 0
        for k in shifts:
            seen = held.clone()
            seen[:, :, position] = held.roll(k, 0)[:, :, position]
            hits += share(carry_last(seen, 0, held[:, 0, -1]), answer.roll(k))
        return hits / len(shifts)

    country, is_ = view(COUNTRY), view(IS)
    first_ready = next(s for s in range(STAGES) if min(ready[s:]) >= 0.8)
    last_swap = max(s for s in range(STAGES) if fetched[s] >= 0.5)
    ok = [ready[0] <= 0.5, last_swap - first_ready >= 3, using["river"] >= 0.5 and using["river"] >= ready[0] + 0.2, country >= 0.5 and country >= 2 * is_]
    print(f"\n1. The bare word: {ready[0]:.0%} right (no own part at all: {none:.0%})")
    print(f"2. Ready from stage {first_ready}, swapping works up to stage {last_swap}")
    print(f"3. Own part from the river question: {using['river']:.0%} right (language question: {using['language']:.0%})")
    print(f"4. Only the last word sees another country: {country:.0%} the other capital. Another \"is\": {is_:.0%}")
    print(f"\n-> {NAME}: " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in enumerate(ok, 1)))


if __name__ == "__main__":
    main()
