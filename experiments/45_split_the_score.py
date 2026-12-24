"""How much of Paris's score comes from France, from "a capital", and from the unknown rest?

The score of a word = what the last word holds at the very end, times the word's
entry. That is a sum, so it can be split without a remainder. What it holds is
    usual    the average of the other countries in this question ("a capital")
    + own    and in the own part we look for two directions at once:
             own = x * France's entry + y * Paris's entry + a remainder
             (entries minus the average of the others of their kind)
Two equations, two unknowns for every country. Solving both at once matters,
because France and Paris overlap. The remainder touches neither of the two.
Lead = the score of Paris minus the average score of the other capitals:
    lead = from "a capital" + France's push (x * overlap) + Paris itself (y)

All steps (start, lookers, thinkers) add up to what it holds at the end, so x and
y can be split over the steps in the same way.

Rules for capitals, fixed before running, needed in BOTH models and BOTH wordings:
  1. France's push is a help, not the main thing: 10-50% of France's push +
     Paris itself. With a wrong country in the place of France: at most a
     quarter of the real push.
  2. Without France's push >= 25% of the capitals are lost.
  3. Without Paris itself <= 25% stay right.
  4. "A capital" decides the kind: with the usual part of the REPEAT question
     instead <= 25% stay right.
  5. The lookers bring France, the thinkers make Paris: lookers bring >= 2/3 of
     x, thinkers >= 2/3 of y.
The other kinds of facts are shown too, without rules.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/45_split_the_score.py
"""

import importlib

import torch

from lab import STAGES, device, model, tokenizer
from which_model import NAME

s = importlib.import_module("41_the_last_step")
PLAIN = importlib.import_module("43_the_word_map").PLAIN
others, share = s.others, s.share


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def solve(own, d, t):
    """x and y so that own - x * d - y * t touches neither d nor t. own may be [row, number] or [row, step, number]."""
    pair = torch.stack([d, t], 1)  # [row, 2, number]
    touch = own @ pair.transpose(1, 2) if own.dim() == 3 else (own[:, None] @ pair.transpose(1, 2))[:, 0]
    inverse = torch.linalg.inv(pair @ pair.transpose(1, 2))
    return touch @ inverse if own.dim() == 3 else (touch[:, None] @ inverse)[:, 0]


@torch.no_grad()
def steps_at_end(q):
    """Every step as it counts at the very end: [word, 1 + 2 * layers, number]. Their sum times the word list gives the scores."""
    steps = torch.cat([q["held"][:, :1, -1], torch.stack([q["fetched"], q["thoughts"]], 2).flatten(1, 2)], 1)
    end = steps.sum(1)
    return steps * (model.model.norm(end) / end)[:, None]


@torch.no_grad()
def split(kind, question=None):
    words, f, r = s.usable(kind, question)
    if len(words) < 10:
        return None
    table, a = model.lm_head.weight, f["answer"]
    w = torch.tensor([tokenizer(" " + x).input_ids[0] for x in words], device=device)
    d, t = unit(table[w] - others(table[w])), table[a] - others(table[a])
    size, t = t.norm(dim=-1), unit(t)
    steps, again = steps_at_end(f), steps_at_end(r).sum(1)
    end = steps.sum(1)
    usual, own = others(end), end - others(end)
    xy = solve(own, d, t)
    x, y = xy[:, :1], xy[:, 1:]
    push = (x[:, 0] * (d * t).sum(-1) * size).mean().item()
    itself = (y[:, 0] * size).mean().item()
    wrong = []
    for k in (1, 2, 3):
        dk = d.roll(k, 0)
        wrong.append((solve(own, dk, t)[:, 0] * (dk * t).sum(-1) * size).mean().item())
    right = lambda h: share(h @ table.T, a)
    per_step = solve(steps - others(steps), d, t).mean(0)  # [step, 2]
    out = {
        "words": len(words), "a capital": ((usual * t).sum(-1) * size).mean().item(), "push": push, "itself": itself, "wrong": sum(wrong) / 3,
        "all": right(end), "no push": right(end - x * d), "no itself": right(end - y * t), "only usual": right(usual),
        "usual+push": right(usual + x * d), "usual+itself": right(usual + y * t), "both": right(usual + x * d + y * t),
        "repeat usual": right(others(again) + own), "per step": per_step,
    }
    return out


def main():
    for wording in ("with examples", "without examples"):
        print(f"\n{NAME}, {wording}\n{'':10}{'words':>6} |{'lead: usual':>13}{'push':>8}{'itself':>8}{'wrong word':>12}{'push share':>12} |{'right without: push':>21}{'itself':>8}{'the kind':>10} |{'right with only: usual':>23}{'+push':>7}{'+itself':>9}{'+both':>7} |{'lookers bring: word':>21}{'answer':>8}{'thinkers: word':>16}{'answer':>8}")
        for kind in s.KINDS:
            o = split(kind, None if wording == "with examples" else PLAIN[kind])
            if o is None:
                print(f"{kind:10}   skipped")
                continue
            p, total = o["per step"], o["per step"].sum(0)
            look, think = (p[1::2].sum(0) / total).tolist(), (p[2::2].sum(0) / total).tolist()
            part = o["push"] / (o["push"] + o["itself"])
            print(f"{kind:10}{o['words']:6} |{o['a capital']:13.1f}{o['push']:8.1f}{o['itself']:8.1f}{o['wrong']:12.2f}{part:12.0%} |{o['no push']:21.0%}{o['no itself']:8.0%}{o['repeat usual']:10.0%} |{o['only usual']:23.0%}{o['usual+push']:7.0%}{o['usual+itself']:9.0%}{o['both']:7.0%} |{look[0]:21.0%}{look[1]:8.0%}{think[0]:16.0%}{think[1]:8.0%}")
            if kind == "capital":
                keep = o, part, look, think
        o, part, look, think = keep
        ok = [0.1 <= part <= 0.5 and abs(o["wrong"]) <= o["push"] / 4, o["no push"] <= 0.75, o["no itself"] <= 0.25, o["repeat usual"] <= 0.25, look[0] >= 2 / 3 and think[1] >= 2 / 3]
        print("-> " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in enumerate(ok, 1)))
        p = o["per step"] / o["per step"].sum(0)
        name = lambda i: "start" if i == 0 else f"{'thinker' if i % 2 == 0 else 'lookers'} {(i - 1) // 2}"
        for col, what in ((0, "France"), (1, "Paris itself")):
            print(f"   {what} comes from: " + ", ".join(f"{name(i)} {p[i, col]:+.0%}" for i in p[:, col].abs().topk(9).indices.sort().values.tolist()))


if __name__ == "__main__":
    main()
