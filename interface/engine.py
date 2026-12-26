"""What the interface shows. It only measures; it does not explain more than we have tested."""

import importlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from lab import STAGES, carry_on, device, model, read, swapped, tokenizer
from sentences import NEW_ENGLISH, NEW_GERMAN, plain
from which_model import DEFAULT, NAME

MAX_PIECES = 60
SHOWN_STAGES = [*range(0, STAGES, 2), STAGES - 1]
# Our explanation was only tested for this question, these countries (experiments 13 and 14) and this AI.
COUNTRIES = importlib.import_module("13_open_the_last_step").COUNTRIES.split()
STUDIED = re.compile(f"The capital city of ({'|'.join(COUNTRIES)}) is called")

# The one sentence whose small parts were looked at (experiment 55, written by 55c).
with_cells = importlib.import_module("53_a_dictionary_of_cells").with_cells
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


def look(prompt):
    """The answer, what else it considered, and which words the answer depends on at each stage."""
    pieces(prompt)  # refuses what cannot be done
    return measure(prompt)


@lru_cache(maxsize=32)  # the same prompt always gives the same measurements
def measure(prompt):
    ids = pieces(prompt)
    held, chance = read(torch.tensor([ids], device=device))
    answer = chance[0].argmax()
    first, rest = nothing_special()
    n = len(ids)
    inside = []
    for stage in SHOWN_STAGES:
        # One copy of the sentence per piece, each with a different piece blanked out.
        copies = held[0, stage].repeat(n, 1, 1)
        copies[range(n), range(n)] = rest[stage]
        copies[0, 0] = first[stage]
        left = torch.cat([carry_on(copies[i : i + 32], stage)[:, answer] for i in range(0, n, 32)]).exp()
        lost = 1 - left / chance[0, answer].exp()
        inside.append([round(x, 3) for x in lost.clamp(0, 1).tolist()])
    with torch.no_grad():
        written = model.generate(torch.tensor([ids], device=device), attention_mask=torch.ones(1, n, device=device),
                                 max_new_tokens=30, do_sample=False, pad_token_id=0)[0, n:]
    return {
        "words": [{"text": t} for t in spell(ids)],
        "answer": tokenizer.decode(written, skip_special_tokens=True),
        "next": top(chance[0]),
        "stages": SHOWN_STAGES,
        "inside": inside,
        "studied": NAME == DEFAULT and bool(STUDIED.fullmatch(prompt.strip())),
        "cells": NAME == DEFAULT and prompt == CELLS["prompt"],
    }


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
