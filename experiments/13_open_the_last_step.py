"""Which parts at the last word turn "France" into "Paris"?

Each layer has 14 lookers (fetch from earlier words) and 1 thinker (works on
what the word holds). We swap single parts between two capital questions.
  brings  = put B's part into A's run: how often does B's answer take over?
  removes = put A's part into B's run: how often is B's answer lost?

Rules, fixed before the first run. Parts are chosen on one half of the
countries and judged on the other half:
  one part explains it  brings >= 50% and removes >= 50% with a single part
  a group explains it   the same, with at most 12 of the 180 scanned parts
  spread out            neither
What do the chosen lookers bring? Swap only them and freeze everything else at
A's values, so no thinker can help:
  the ready answer      frozen works at least half as often as unfrozen
  raw material          frozen works less than a quarter as often
  unclear               in between

Run from the project folder:
    .venv/Scripts/python.exe experiments/13_open_the_last_step.py
"""

import random

import torch

from lab import STAGES, carry_on, device, model, read, tokenizer
from parts import HEADS, looker_adds, read_parts, swap_parts

FIRST, SIZES, PAIRS = 12, (1, 2, 3, 5, 8, 12), 40
COUNTRIES = ("France Germany Italy Spain Japan China Egypt Poland Greece Sweden Denmark Turkey Cuba Peru Austria Ireland "
             "Portugal Finland Hungary Thailand Vietnam Israel Iraq Chile Kenya Iran Russia Norway Mexico Brazil Canada Ukraine")
ANIMALS = "dog cat horse cow sheep pig goat lion bear wolf fox duck goose chicken frog bee bird deer rabbit fish"
SCANNED = [(n, h) for n in range(FIRST, STAGES) for h in range(HEADS)] + [(n, "thinker") for n in range(FIRST, STAGES)]
name = lambda part: f"thinker {part[0]}" if part[1] == "thinker" else f"looker {part[0]}.{part[1]}"


class Question:
    """One question about many words, with everything the model did for it."""

    def __init__(self, text, words):
        words = [w for w in words.split() if len(tokenizer(" " + w).input_ids) == 1]
        ids = torch.tensor([tokenizer(text.format(w)).input_ids for w in words], device=device)
        answer = read(ids)[1].argmax(-1)
        real = [any(c.isalpha() for c in tokenizer.decode(a)) and tokenizer.decode(a).strip().lower() not in ("the", "a") for a in answer]
        self.words = [w for w, ok in zip(words, real) if ok]
        self.ids = ids[torch.tensor(real, device=device)]
        self.spot = (self.ids != self.ids[0]).any(0).nonzero()[0].item()
        self.held, self.chance = read(self.ids)
        self.answer = self.chance.argmax(-1)
        self.looks, self.thoughts = read_parts(self.ids)

    def pairs(self, which, rng):
        options = [(a, b) for a in which for b in which if self.answer[a] != self.answer[b]]
        a, b = zip(*rng.sample(options, min(PAIRS, len(options))))
        return torch.tensor(a, device=device), torch.tensor(b, device=device)

    def swap(self, a, b, parts, freeze=False):
        """A's run with these parts from B. freeze: hold all other scanned parts at A's values."""
        lookers, thinkers = [p for p in parts if p[1] != "thinker"], [p[0] for p in parts if p[1] == "thinker"]
        if not freeze:
            return swap_parts(self.held[a], self.looks[b], self.thoughts[b], lookers, thinkers)
        looks, thoughts = self.looks[a].clone(), self.thoughts[a].clone()
        for n, h in lookers:
            looks[:, n, h] = self.looks[b][:, n, h]
        thoughts[:, thinkers] = self.thoughts[b][:, thinkers]
        return swap_parts(self.held[a], looks, thoughts, [p for p in SCANNED if p[1] != "thinker"], list(range(FIRST, STAGES)))

    def brings(self, a, b, parts, freeze=False):
        return (self.swap(a, b, parts, freeze).argmax(-1) == self.answer[b]).float().mean().item()

    def removes(self, a, b, parts):
        return (self.swap(b, a, parts).argmax(-1) != self.answer[b]).float().mean().item()

    def shift(self, a, b, parts):
        """How far the chances move from A's answer to B's. Only used for ranking."""
        row = torch.arange(len(a), device=device)
        lean = lambda lp: lp[row, self.answer[b]] - lp[row, self.answer[a]]
        start, end = lean(self.chance[a]), lean(self.chance[b])
        return ((lean(self.swap(a, b, parts)) - start) / (end - start)).median().item()


def main():
    rng = random.Random(0)
    q = Question("The capital city of {} is called", COUNTRIES)
    print(", ".join(f"{w}>{tokenizer.decode(a).strip()}" for w, a in zip(q.words, q.answer)))
    order = list(range(len(q.words)))
    rng.shuffle(order)
    half = len(order) // 2
    find, test = q.pairs(order[:half], rng), q.pairs(order[half:], rng)
    print(f"{half} countries to choose parts, {len(order) - half} others to judge them. {len(find[0])} and {len(test[0])} pairs.")

    shifts = {p: q.shift(*find, [p]) for p in SCANNED}
    ranked = sorted(SCANNED, key=lambda p: -shifts[p])
    print("\nThe ten strongest single parts on the first half (shift), and on the new countries (shift, brings, removes):")
    for p in ranked[:10]:
        print(f"  {name(p):13}{shifts[p]:6.0%}   |{q.shift(*test, [p]):6.0%}{q.brings(*test, [p]):8.0%}{q.removes(*test, [p]):8.0%}")

    print("\nStrongest parts together, judged on the new countries. Random = 10 other sets of the same size.")
    print(f"{'parts':>5}{'brings':>9}{'removes':>9}{'random brings':>16}{'random removes':>16}   (first half: brings, removes)")
    chosen = None
    for k in SIZES:
        top = ranked[:k]
        sets = [rng.sample([p for p in SCANNED if p not in top], k) for _ in range(10)]
        first_half = q.brings(*find, top), q.removes(*find, top)
        if chosen is None and min(first_half) >= 0.5:
            chosen = top
        rand = [sum(f(*test, s) for s in sets) / 10 for f in (q.brings, q.removes)]
        print(f"{k:5}{q.brings(*test, top):9.0%}{q.removes(*test, top):9.0%}{rand[0]:16.0%}{rand[1]:16.0%}   ({first_half[0]:.0%}, {first_half[1]:.0%})")

    everything = q.brings(*test, SCANNED)
    print(f"All {len(SCANNED)} scanned parts together bring it in {everything:.0%}")
    if chosen is None:
        print("\nVERDICT: spread out. No set of up to 12 parts passed on the first half.")
        chosen = ranked[:12]
    else:
        passed = min(q.brings(*test, chosen), q.removes(*test, chosen)) >= 0.5
        print(f"\nChosen on the first half: {', '.join(map(name, chosen))}")
        print("VERDICT: " + (("one part explains it" if len(chosen) == 1 else "a group explains it") if passed else "spread out (the chosen set failed on new countries)"))

    lookers = [p for p in chosen if p[1] != "thinker"]
    print(f"\nWhat do the {len(lookers)} chosen lookers bring?")
    free, frozen = q.brings(*test, lookers), q.brings(*test, lookers, freeze=True)
    print(f"  Lookers alone, everything else free:   {free:.0%}")
    print(f"  Lookers alone, everything else frozen: {frozen:.0%}")
    print("  VERDICT: " + ("too weak alone to tell" if free < 0.25 else "the ready answer" if frozen >= free / 2 else "raw material" if frozen < free / 4 else "unclear"))

    # Read what each looker adds directly as words. A hint, not proof.
    with torch.no_grad():
        country_ids = torch.tensor([tokenizer(" " + w).input_ids[0] for w in q.words], device=device)
        me = torch.arange(len(q.words), device=device)
        hit = lambda add, ids: ((s := model.lm_head(add)[:, ids]) - s.mean(0)).argmax(1).eq(me).float().mean().item()
        print(f"  Read directly as words (guessing = {1 / len(me):.0%}):  its answer (Paris) / its country (France)")
        for n, h in lookers:
            add = looker_adds(q.looks, n, h)
            print(f"    {name((n, h)):13}{hit(add, q.answer):5.0%} / {hit(add, country_ids):.0%}")

    # Where do they look? The library only shows this in its slower mode.
    model.set_attn_implementation("eager")
    with torch.no_grad():
        looking = model(q.ids, use_cache=False, output_attentions=True, logits_to_keep=1).attentions
    model.set_attn_implementation("sdpa")
    print("  Share of their attention that goes to the country word: "
          + ", ".join(f"{n}.{h} {looking[n][:, h, -1, q.spot].mean():.0%}" for n, h in lookers))

    print("\nThe same parts on other questions (brings, against all scanned parts together):")
    for title, text, words in [("language", "The main language of {} is called", COUNTRIES),
                               ("capital, new wording", "The name of the capital of {} is", COUNTRIES),
                               ("baby animal", "The baby of the {} is called a", ANIMALS)]:
        other = Question(text, words)
        a, b = other.pairs(range(len(other.words)), random.Random(1))
        print(f"  {title:22}{other.brings(a, b, chosen):5.0%} of {other.brings(a, b, SCANNED):.0%}   ({len(other.words)} words, {len(a)} pairs)")


if __name__ == "__main__":
    main()
