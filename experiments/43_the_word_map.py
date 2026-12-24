"""Does the AI use that France lies close to Paris in its word list?

In the word list the own answer is the nearest one of its kind for 86-100% of
the words (42). That can be used in two places: at the START, where a word is
turned into numbers, and at the END, where the answer is read out.

Everything is measured minus the average of the other words of the same kind.
"Nearness" of France to Paris = how far France's entry reaches in the direction
of Paris's entry. All moves are the smallest that do the job.
  away     start: France is no nearer to Paris than to the other capitals on average
  towards  start: France is as near to Berlin as it was to Paris, and the other
           way round
  random   start: a move as long as "towards" in a random direction
  end      the part of Paris's entry that reaches in the direction of France is
           taken out, only for reading the answer. Compared: as much in the
           direction of another word of the same kind.

Five kinds of facts, two wordings: with two solved examples in front, and without.
A kind is skipped in a wording if fewer than 10 words are usable there.

Rules, fixed before running, on the average over the kinds, needed in BOTH
models and BOTH wordings:
  1. away: >= 50% of the facts are lost, random loses at most half as many.
  2. towards: >= 50% give the answer of the other word (Berlin).
  3. After "towards" the word is still recognised: >= 75% are still repeated right.
  4. end: >= 50% are lost, the other direction loses at most half as many.
The start of the map is used if 1, 2 and 3 are true, the end if 4 is. If "away"
loses <= 10% and "towards" gives <= 10%, the start is NOT used. Else: partly.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/43_the_word_map.py
"""

import importlib

import torch

from lab import LEAD, carry_on, device, model, read, tokenizer
from which_model import NAME

s = importlib.import_module("41_the_last_step")
others, share = s.others, s.share
PLAIN = {
    "capital": "The capital city of {} is called",
    "language": "The language spoken in {} is called",
    "opposite": "The opposite of the word {} is the word",
    "past": "The past tense of the verb {} is the word",
    "plural": "The plural of the word {} is the word",
}
SHIFTS = (1, 2, 3)  # every word is moved towards the answers of 3 others


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def nearness(entry, answers):
    """[word, answer]: how far each word reaches in the direction of each answer. Both minus the average of the others."""
    return (entry - others(entry)) @ unit(answers - others(answers)).T


def set_nearness(entry, answers, which, wanted):
    """The smallest move of every word that gives it the wanted nearness to its chosen answers.

    which, wanted: [word, chosen]. The average of the others counts as fixed.
    """
    d = unit(answers - others(answers))[which]  # [word, chosen, number]
    now = nearness(entry, answers).gather(1, which)
    return torch.linalg.solve(d @ d.transpose(1, 2), (wanted - now)[..., None]).transpose(1, 2).bmm(d)[:, 0]


def away(entry, answers):
    near, many = nearness(entry, answers), len(entry)
    rest = (near.sum(1) - near.diagonal()) / (many - 1)
    return set_nearness(entry, answers, torch.arange(many, device=entry.device)[:, None], rest[:, None])


def towards(entry, answers, k):
    near, own = nearness(entry, answers), torch.arange(len(entry), device=entry.device)
    which = torch.stack([own, own.roll(k)], 1)
    return set_nearness(entry, answers, which, near.gather(1, which).flip(1))


def usable(question, repeat, words):
    words = [w for w in words if len(tokenizer(" " + w).input_ids) == 1]
    ask = lambda text: read(torch.tensor([LEAD + tokenizer(text.format(w)).input_ids for w in words], device=device))
    (held, chance), (again, chance_r) = ask(question), ask(repeat)
    entry = torch.tensor([tokenizer(" " + w).input_ids[0] for w in words], device=device)
    said = [tokenizer.decode(x) for x in chance.argmax(-1)]
    good = [i for i, w in enumerate(words) if said[i][:1] == " " and said[i][1:].isalpha() and said[i] != " " + w and said.count(said[i]) == 1 and chance_r[i].argmax() == entry[i]]
    place = lambda text: len(LEAD) + len(tokenizer(text.split("{}")[0].rstrip()).input_ids)
    return [words[i] for i in good], entry[good], chance.argmax(-1)[good], held[good, 0], again[good, 0], place(question), place(repeat)


@torch.no_grad()
def measure(question, repeat, words):
    words, w, a, start, start_r, at, at_r = usable(question, repeat, words)
    many = len(words)
    if many < 10:
        return many, None
    table = model.lm_head.weight
    entry, answers = table[w], table[a]
    assert torch.equal(start[:, at], entry) and torch.equal(start_r[:, at_r], entry)
    dice = torch.Generator(device=device).manual_seed(0)

    def moved(x, where, move):
        x = x.clone()
        x[:, where] += move
        return torch.cat([carry_on(part, 0) for part in x.split(25)])

    out = {"nearest": share(nearness(entry, answers), torch.arange(many, device=device))}
    out["lost away"] = 1 - share(moved(start, at, away(entry, answers)), a)
    rows = []
    for k in SHIFTS:
        move = towards(entry, answers, k)
        noise = unit(torch.randn(move.shape, generator=dice, device=device)) * move.norm(dim=-1, keepdim=True)
        chance = moved(start, at, move)
        rows.append([share(chance, a.roll(k)), share(chance, a), share(moved(start_r, at_r, move), w), 1 - share(moved(start, at, noise), a),
                     (move.norm(dim=-1) / (entry - others(entry)).norm(dim=-1)).mean().item(),
                     share(nearness(entry, answers) + move @ unit(answers - others(answers)).T, torch.arange(many, device=device).roll(k))])
    out |= dict(zip(("other", "stays", "repeated", "lost random", "size", "nearest is other"), torch.tensor(rows).mean(0).tolist()))

    # The end: what is read out, with a changed entry for the own answer.
    grab = []
    handle = model.lm_head.register_forward_pre_hook(lambda _m, args: grab.append(args[0][:, -1]))
    logits = torch.cat([carry_on(part, 0) for part in start.split(25)])
    handle.remove()
    final = torch.cat(grab)
    d, own = unit(entry - others(entry)), answers - others(answers)
    part = (own * d).sum(-1, keepdim=True)

    def reread(change):
        new = logits.clone()  # log-chances: the same as scores for finding the highest
        new[torch.arange(many), a] += (final * change).sum(-1)
        return 1 - share(new, a)

    out["lost end"] = reread(-part * d)
    out["lost end other"] = sum(reread(-part * d.roll(k, 0)) for k in SHIFTS) / len(SHIFTS)
    return many, out


COLUMNS = ("nearest", "size", "nearest is other", "lost away", "lost random", "other", "stays", "repeated", "lost end", "lost end other")


def main():
    verdicts = []
    for wording in ("with examples", "without examples"):
        print(f"\n{NAME}, {wording}\n{'':10}{'words':>6}" + "".join(f"{c:>18}" for c in COLUMNS))
        rows = []
        for kind, (fact, repeat, words) in s.KINDS.items():
            many, out = measure(fact if wording == "with examples" else PLAIN[kind], repeat, words)
            if out is None:
                print(f"{kind:10}{many:6}   skipped")
                continue
            rows.append([out[c] for c in COLUMNS])
            print(f"{kind:10}{many:6}" + "".join(f"{x:18.0%}" for x in rows[-1]))
        m = dict(zip(COLUMNS, torch.tensor(rows).mean(0).tolist()))
        print(f"{'average':16}" + "".join(f"{m[c]:18.0%}" for c in COLUMNS))
        ok = [m["lost away"] >= 0.5 and m["lost random"] <= m["lost away"] / 2, m["other"] >= 0.5, m["repeated"] >= 0.75, m["lost end"] >= 0.5 and m["lost end other"] <= m["lost end"] / 2]
        not_used = m["lost away"] <= 0.1 and m["other"] <= 0.1
        print("-> " + ", ".join(f"rule {i} {'true' if o else 'NOT true'}" for i, o in enumerate(ok, 1)) + f". Start: {'used' if all(ok[:3]) else 'NOT used' if not_used else 'partly'}. End: {'used' if ok[3] else 'not shown'}")


if __name__ == "__main__":
    main()
