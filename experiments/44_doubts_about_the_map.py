"""Two doubts about 43, looked at afterwards, without rules.

  1. The end. To say Paris, the last word must point towards Paris's entry. The
     part in the direction of France is a piece of that entry. Perhaps taking out
     ANY piece that large breaks the answer. The fair comparison: a direction that
     reaches just as far into Paris's entry as France does, but is random otherwise.
  2. The start. After "towards" many words were no longer repeated right. Did
     France simply become Germany? What does the repeat question say then?

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/44_doubts_about_the_map.py
"""

import importlib

import torch

from lab import carry_on, device, model
from which_model import NAME

m = importlib.import_module("43_the_word_map")
others, share, unit = m.others, m.share, m.unit


def as_near(d, own, dice):
    """Random directions with the same nearness to `own` as d has."""
    u = unit(own)
    cos = (d * u).sum(-1, keepdim=True)
    noise = torch.randn(own.shape, generator=dice, device=own.device)
    noise = unit(noise - (noise * u).sum(-1, keepdim=True) * u)
    return cos * u + (1 - cos**2).clamp_min(0).sqrt() * noise


@torch.no_grad()
def main():
    dice = torch.Generator(device=device).manual_seed(0)
    for wording in ("with examples", "without examples"):
        print(f"\n{NAME}, {wording}\n{'':10}{'end, lost without: the word':>28}{'as large a random piece':>25}{'lies in the last word: word':>30}{'random piece':>14} |{'start, repeat after the move says: the word':>45}{'the other word':>16}")
        for kind, (fact, repeat, words) in m.s.KINDS.items():
            words, w, a, start, start_r, at, at_r = m.usable(fact if wording == "with examples" else m.PLAIN[kind], repeat, words)
            many = len(words)
            if many < 10:
                continue
            table = model.lm_head.weight
            entry, answers = table[w], table[a]
            grab = []
            handle = model.lm_head.register_forward_pre_hook(lambda _m, args: grab.append(args[0][:, -1]))
            logits = torch.cat([carry_on(x, 0) for x in start.split(25)])
            handle.remove()
            final = torch.cat(grab)
            own, d = answers - others(answers), unit(entry - others(entry))
            fin = unit(final - others(final))

            def lost(d):
                new = logits.clone()
                new[torch.arange(many), a] -= (own * d).sum(-1) * (final * d).sum(-1)
                return 1 - share(new, a)

            tries = [as_near(d, own, dice) for _ in range(20)]
            rnd = sum(lost(t) for t in tries) / 20
            inside, inside_r = (fin * d).sum(-1).mean().item(), sum((fin * t).sum(-1).mean().item() for t in tries) / 20
            says = []
            for k in m.SHIFTS:
                x = start_r.clone()
                x[:, at_r] += m.towards(entry, answers, k)
                c = torch.cat([carry_on(p, 0) for p in x.split(25)])
                says.append((share(c, w), share(c, w.roll(k))))
            says = torch.tensor(says).mean(0).tolist()
            print(f"{kind:10}{lost(d):28.0%}{rnd:25.0%}{inside:30.2f}{inside_r:14.2f} |{says[0]:45.0%}{says[1]:16.0%}")


if __name__ == "__main__":
    main()
