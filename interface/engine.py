"""What the interface shows. It only measures; it does not explain more than we have tested."""

import base64
import importlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from lab import STAGES, carry_on, device, layers, model, read, swapped, tokenizer
from sentences import NEW_ENGLISH, NEW_GERMAN, plain
from which_model import DEFAULT, NAME

MAX_PIECES = 60
SHOWN_STAGES = [*range(0, STAGES, 2), STAGES - 1]
# Our explanation was only tested for this question, these countries (experiments 13 and 14) and this AI.
COUNTRIES = importlib.import_module("13_open_the_last_step").COUNTRIES.split()
STUDIED = re.compile(f"The capital city of ({'|'.join(COUNTRIES)}) is called")

# The one sentence whose small parts were looked at (experiment 55, written by 55c).
with_cells = importlib.import_module("53_a_dictionary_of_cells").with_cells
# The cells we can recognise in any sentence (54 and 55, written by 56). On: at least half as strong as at its peak.
DICTIONARY = json.loads(Path(__file__).with_name("dictionary.json").read_text(encoding="utf-8")) if NAME == DEFAULT else []
CELLS = json.loads(Path(__file__).with_name("cells.json").read_text(encoding="utf-8"))


class Refused(ValueError):
    """The request cannot be done; the message says why."""


def pieces(text):
    if not isinstance(text, str) or not text.strip():
        raise Refused("Write a prompt first.")
    ids = tokenizer(text).input_ids
    if len(ids) > MAX_PIECES:
        raise Refused(f"This prompt has {len(ids)} pieces. The limit is {MAX_PIECES}, so please shorten it.")
    return ids


def spell(ids):
    """The text of each piece. A letter can be split over pieces; its text then goes to the last of them."""
    out, done = [], ""
    for n in range(1, len(ids) + 1):
        text = tokenizer.decode(ids[:n], clean_up_tokenization_spaces=False)
        if text.endswith("\ufffd"):
            out.append("")
            continue
        out.append(text[len(done):])
        done = text
    return out


def top(chance, count=6):
    p, i = chance.exp().topk(count)
    return [{"word": tokenizer.decode(b), "chance": round(a, 4)} for a, b in zip(p.tolist(), i.tolist())]


@lru_cache(maxsize=1)
def nothing_special():
    """The average of what the model holds, over 80 ordinary sentences: [stage, number].

    The first piece of a text always holds unusually large numbers, so it gets
    its own average.
    """
    first, rest = [], []
    for text in plain("English") + NEW_ENGLISH + plain("German") + NEW_GERMAN:
        held = read(torch.tensor([tokenizer(text).input_ids], device=device))[0][0]
        first.append(held[:, 0])
        rest.append(held[:, 1:].mean(1))
    return torch.stack(first).mean(0), torch.stack(rest).mean(0)


def run(prompt):
    """The calculation, round by round, as a stream of messages: start, 25 times a state, end. Refuses before it starts."""
    return stream(prompt, pieces(prompt))


@torch.no_grad()
def one_pass(ids):
    """What the model holds (after 0 to 24 rounds), its chances, and the numbers of every cell in DICTIONARY: [cell, word]."""
    found, handles = {}, []
    for n in {c["layer"] for c in DICTIONARY}:
        handles.append(layers[n].mlp.down_proj.register_forward_pre_hook(lambda _m, a, n=n: found.__setitem__(n, a[0][0])))
    handles.append(layers[-1].register_forward_hook(lambda _m, _a, out: found.__setitem__("end", (out[0] if isinstance(out, tuple) else out)[None])))
    try:
        held, chance = read(torch.tensor([ids], device=device))
    finally:
        for h in handles:
            h.remove()
    return torch.cat([held, found["end"].reshape(1, 1, len(ids), -1)], 1), chance[0], [((found[c["layer"]][:, c["cell"]] * c["sign"] - c["mid"]) / (c["peak"] - c["mid"])).tolist() for c in DICTIONARY]


def recognised(strengths, layer):
    """The known cells that are on in this layer. The first two pieces are left out: we never tested cells there."""
    return [{"when": c["when"], "pushes": c["pushes"], "test": c["test"], "word": j, "strength": round(x, 2), "part": c["cell"]}
            for c, row in zip(DICTIONARY, strengths) if c["layer"] == layer
            for j, x in enumerate(row) if j >= 2 and x >= 0.5]


def needed(held, stage, chance):
    """Per word: how much of the chance of the answer is lost when we cover that word at this stage."""
    n, answer, (first, rest) = held.shape[2], chance.argmax(), nothing_special()
    # One copy of the sentence per piece, each with a different piece blanked out.
    copies = held[0, stage].repeat(n, 1, 1)
    copies[range(n), range(n)] = rest[stage]
    copies[0, 0] = first[stage]
    left = torch.cat([carry_on(copies[i : i + 32], stage)[:, answer] for i in range(0, n, 32)]).exp()
    return [round(x, 3) for x in (1 - left / chance[answer].exp()).clamp(0, 1).tolist()]


@torch.no_grad()
def guess_now(numbers):
    """What the model would say if it had to stop here: its own last step, used too early."""
    return top(model.lm_head(model.model.norm(numbers[None]))[0].log_softmax(-1), 4)


def picture(numbers):
    """All numbers of all words as small whole numbers for drawing (-127 to 127), on one scale per round."""
    usual = numbers[1:].abs().median() if len(numbers) > 1 else numbers.abs().median()
    small = (numbers / usual * 32).round().clamp(-127, 127).to(torch.int8)
    return base64.b64encode(small.cpu().numpy().tobytes()).decode()


def few(numbers):
    """The first five real numbers of every word."""
    return [[float(f"{x:.2g}") for x in word[:5]] for word in numbers.tolist()]


def stream(prompt, ids):
    held, chance, strengths = one_pass(ids)
    yield {"words": [{"text": t} for t in spell(ids)], "rounds": STAGES, "numbers": held.shape[-1],
           "parts": layers[0].mlp.down_proj.in_features, "known": len(DICTIONARY),
           "studied": NAME == DEFAULT and bool(STUDIED.fullmatch(prompt.strip())), "cells": NAME == DEFAULT and prompt == CELLS["prompt"]}
    for done in range(STAGES):  # done = rounds finished; the last round is the end message
        yield {"round": done, "picture": picture(held[0, done]), "first": few(held[0, done]),
               "guess": guess_now(held[0, done, -1]), "on": recognised(strengths, done - 1),
               **({"needed": needed(held, done, chance)} if done in SHOWN_STAGES else {})}
    yield {"round": STAGES, "picture": picture(held[0, STAGES]), "first": few(held[0, STAGES]), "next": top(chance), "on": recognised(strengths, STAGES - 1)}


def cells(prompt):
    """What the AI guesses with small parts switched off (set to what they do on average), for the one sentence we studied."""
    if NAME != DEFAULT or prompt != CELLS["prompt"]:
        raise Refused(f"We only looked at the small parts for \"{CELLS['prompt']}\".")
    return measure_cells()


@lru_cache(maxsize=1)
def measure_cells():
    ids, all_30 = pieces(CELLS["prompt"]), CELLS["cells"]
    off = lambda some: {(c["layer"], c["cell"]): c["usual"] for c in some}
    groups = {"none": [], "sitting": [c for c in all_30 if c["sitting"]], "rest": [c for c in all_30 if not c["sitting"]],
              "all": all_30, "others": CELLS["just_as_active"]}
    chance = with_cells(ids, [off(g) for g in groups.values()] + [off([c]) for c in all_30])
    answer = chance[0].argmax()
    return {
        "off": {name: top(chance[i]) for i, name in enumerate(groups)},
        "answer": tokenizer.decode(answer),
        "back": CELLS["back"],
        "cells": [{"round": c["layer"] + 1, "number": c["cell"], "without": round(x, 4),
                   **{k: c[k] for k in ("where", "does", "where_test", "does_test", "sitting", "checked")}}
                  for c, x in zip(all_30, chance[len(groups):, answer].exp().tolist())],
    }


def swap(prompt, position, word, stage):
    """Replace one word INSIDE the model at one stage, with what it would hold for another word."""
    ids = pieces(prompt)
    if type(position) is not int or not 0 <= position < len(ids):
        raise Refused("Choose a word from the prompt first.")
    if type(stage) is not int or not 0 <= stage < STAGES:
        raise Refused(f"The stage must be between 0 and {STAGES - 1}.")
    if not isinstance(word, str) or not word.strip():
        raise Refused("Write the word you want to put in.")
    space = " " if tokenizer.decode(ids[position]).startswith(" ") else ""
    new = tokenizer(space + word.strip()).input_ids
    if len(new) != 1:
        raise Refused(f"The model splits \"{word.strip()}\" into {len(new)} pieces. A swap needs a word that is one piece, usually a short, common one.")
    other = ids[:position] + new + ids[position + 1 :]
    held, chance = read(torch.tensor([ids, other], device=device))
    after = swapped(held[:1], stage, held[1:, stage], [position])[0]
    a, b, now = chance[0].argmax(), chance[1].argmax(), after.argmax()
    return {
        "before": top(chance[0]), "other": top(chance[1]), "after": top(after),
        "other_prompt": tokenizer.decode(other),
        "outcome": "tie" if a == b else "same" if now == a else "other" if now == b else "else",
    }
