"""Blank out words inside the model, and see how much of the answer's chance is kept."""

import re

import torch

from lab import carry_on

GRAMMAR = set("the a an and or but nor of to in on at by for from with as into onto over under after before between during "
              "through against about than that which who whom whose this these those it its he she they them his her their "
              "him we us our you your i my me is are was were be been being has have had do does did will would can could "
              "may might must shall should not no if when while where because so such there then also both each all any some "
              "one other more most up out off down only".split())


def kept_without(held, chance, answer, stage, positions, blank):
    """Share of the answer's chance that is left: [sentence]. 1 = nothing lost, may be above 1.

    held: from read(). blank: [sentence, token, number], what to put at these positions at this stage.
    """
    new = held[:, stage].clone()
    positions = list(positions)
    new[:, positions] = blank[:, positions]
    pick = lambda c: c.gather(1, answer[:, None])[:, 0]
    return (pick(carry_on(new, stage)) - pick(chance)).exp()


def handover(kept, enough=0.5):
    """The first stage from which the answer survives, at that and every later stage.

    kept: [sentence, stage]. Gives the number of stages if it never survives.
    """
    bad = kept < enough
    stages = torch.arange(1, kept.shape[1] + 1, device=kept.device)
    return (bad * stages).amax(1)


def kind_of_answer(text, answer):
    """A simple sorting of answers, decided by rules only. The first that fits counts."""
    word = answer.strip()
    if any(c.isdigit() for c in word):
        return "number"
    if not any(c.isalpha() for c in word):
        return "other sign"
    if not answer.startswith(" "):
        return "rest of a word"
    if word.lower() in GRAMMAR:
        return "grammar"
    if word.lower() in re.findall(r"\w+", text.lower()):
        return "repeat"
    return "name" if word[0].isupper() else "other word"
