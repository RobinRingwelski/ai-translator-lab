"""Doubts about 45, looked at afterwards, without rules. Capitals only.

  A  Is "Paris itself" about Paris, or about anything French? We solve again with
     a third direction, the language of the country. And with the capital of
     another country in the place of Paris: that should give about 0.
  B  Does the last word also get Paris when it only has to repeat "France"?
  C  In 45 the lookers brought a large part of Paris. Was it lying ready at the
     country word? We freeze the own part of that word after layer 0, so that it
     is nothing but "France" (40), and only the last word sees it like that. If the
     lookers still bring Paris, the fetching itself turns France into Paris.

All numbers are in points of the score, as in 45.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/46_who_brings_paris.py
"""

import importlib

import torch

from fingerprint import last_word_only
from lab import STAGES, device, layers, model, tokenizer
from which_model import NAME

m = importlib.import_module("45_split_the_score")
s, others, share, unit = m.s, m.others, m.share, m.unit
frozen = importlib.import_module("39_trace_it_back").frozen


def again(q, position):
    """The last word calculated again, seeing the word at this position with its own part frozen after layer 0."""
    seen = q["held"].clone()
    seen[:, :, position] = frozen(q["held"][:, :, position], 1)
    look, h = last_word_only(seen), q["held"][:, 0, -1]
    fetched, thoughts = [], []
    for n, layer in enumerate(layers):
        fetched.append(layer.self_attn.o_proj(look(n, h).flatten(1)))
        h = h + fetched[-1]
        thoughts.append(layer.mlp(layer.post_attention_layernorm(h)))
        h = h + thoughts[-1]
    return {"held": q["held"], "fetched": torch.stack(fetched, 1), "thoughts": torch.stack(thoughts, 1)}


@torch.no_grad()
def main():
    table = model.lm_head.weight
    for wording, position in (("with examples", -2), ("without examples", -3)):
        words, f, r = s.usable("capital", None if wording == "with examples" else m.PLAIN["capital"])
        a = f["answer"]
        w = torch.tensor([tokenizer(" " + x).input_ids[0] for x in words], device=device)
        lan = s.ask(s.KINDS["language"][0], words)["answer"]
        entry = lambda x: table[x] - others(table[x])
        d, t, size = unit(entry(w)), unit(entry(a)), entry(a).norm(dim=-1)
        steps = m.steps_at_end(f)
        own = steps.sum(1) - others(steps.sum(1))
        print(f"\n{NAME}, {wording}, {len(words)} capitals")

        def points(steps, t=t, size=size):
            xy = m.solve(steps - others(steps), d, t)
            return torch.stack([xy[..., 0] * (d * t).sum(-1)[:, None], xy[..., 1]], -1).mul(size[:, None, None]).mean(0)  # [step, push / itself]

        l = entry(lan)
        three = torch.stack([d, t, unit(l + 1e-6 * torch.randn_like(l))], 1)
        solved = torch.linalg.solve(three @ three.transpose(1, 2), (three @ own[..., None]))[..., 0]
        wrong = [points(steps, t.roll(k, 0), size.roll(k)).sum(0)[1].item() for k in (1, 2, 3)]
        print(f"A. Paris itself {points(steps).sum(0)[1]:.1f}; with the language as a third direction {(solved[:, 1] * size).mean():.1f}; a wrong capital {sum(wrong) / 3:.1f}")
        cold = again(f, position)
        said = (cold["held"][:, 0, -1] + cold["fetched"].sum(1) + cold["thoughts"].sum(1))
        print(f"   (frozen: {share(model.lm_head(model.model.norm(said)), a):.0%} right)")
        rows = {"capital question": steps, "repeat question": m.steps_at_end(r), "capital question, France frozen": m.steps_at_end(cold)}
        print(f"{'B, C.':38}{'France push: lookers':>22}{'thinkers':>10}{'Paris itself: lookers':>24}{'thinkers':>10}   largest lookers for Paris itself")
        for name, x in rows.items():
            p = points(x)
            look, think = p[1::2], p[2::2]
            print(f"   {name:35}{look[:, 0].sum():22.1f}{think[:, 0].sum():10.1f}{look[:, 1].sum():24.1f}{think[:, 1].sum():10.1f}   " + ", ".join(f"{n}: {look[n, 1]:.1f}" for n in look[:, 1].topk(3).indices.tolist()))


if __name__ == "__main__":
    main()
