"""A closer look after 39, without rules: after one layer, is it "Paris" that is ready, or only "France"?

In 39 the own part of the country word could be frozen after a single layer.
That can mean two things: the fact is ready there, or the word is only
recognisable, and the fetching itself turns France into Paris.

  A  Does the question matter? The own part after layer 0 from the river
     question, and from two texts that have nothing to do with countries' facts,
     is frozen into the capital question.
  B  What does that first layer do? Only its thinker or only its lookers may
     work on the own part.
  C  What do the lookers bring to the last word? Their own part is read straight
     as words, among all the countries, capitals and languages of our list.
     Once untouched, once with the country word frozen after layer 0. Then
     nothing after layer 0 can have turned the country word into its capital.
     Luck would be a third per kind. A copied word says "country".
  D  Is Paris made at the last word? Its own part, read in the same way after
     every step. And: the late thinkers there lose only their own part (they give
     the average of the other countries). The lookers do their work as usual.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/40_france_or_paris.py
"""

import importlib

import torch

from fingerprint import last_word_only, replace_thinkers
from lab import LEAD, STAGES, device, hold_word, layers, model, read, tokenizer
from which_model import NAME

t = importlib.import_module("39_trace_it_back")
others, frozen, share, COUNTRY = t.others, t.frozen, t.share, t.COUNTRY


@torch.no_grad()
def main():
    q = t.usable()
    held, answer = q["capital"]["held"], q["capital"]["answer"]
    word, many = held[:, :, COUNTRY], len(answer)
    usual = others(word)
    size = (word - usual).norm(dim=-1, keepdim=True)
    ids = {c: tokenizer(" " + c).input_ids for c in t.first.COUNTRIES}
    names = [c for c in t.first.COUNTRIES if len(ids[c]) == 1]
    cap_all = t.first.ask("capital", names)["answer"].tolist()
    names = [names[cap_all.index(a)] for a in answer.tolist()]
    entries = torch.tensor([ids[c][0] for c in names], device=device)
    print(f"{NAME}, {many} countries")

    def with_own(own):
        """The capital question, with this own part at the country word from stage 1 on, in the normal size."""
        own = own / own.norm(dim=-1, keepdim=True)
        given = usual + own[:, None] * size
        return share(hold_word(held, COUNTRY, given, 1), answer)

    print("A. Own part after layer 0, frozen into the capital question. Right:")
    print(f"   from the capital question itself {with_own(word[:, 1] - others(word[:, 1])):.0%}")
    print(f"   from the river question {with_own(q['river']['held'][:, 1, COUNTRY] - others(q['river']['held'][:, 1, COUNTRY])):.0%}")
    for text in ("Yesterday my neighbour talked about {}", "This old book is not about {}"):
        x = read(torch.tensor([LEAD + tokenizer(text.format(c)).input_ids for c in names], device=device))[0][:, 1, -1]
        print(f"   from \"{text.format('...')}\" {with_own(x - others(x)):.0%}")

    print("B. What layer 0 does with the own part. Right:")
    layer = layers[0]
    n = held.shape[2]
    turn = model.model.rotary_emb(held[:, 0], torch.arange(n, device=device)[None])
    mask = torch.full((n, n), float("-inf"), device=device).triu(1)[None, None]
    h0 = held[:, 0]
    seen = layer.self_attn(layer.input_layernorm(h0), position_embeddings=turn, attention_mask=mask)[0]
    think = lambda x: layer.mlp(layer.post_attention_layernorm(x))
    look, start = seen[:, COUNTRY], h0[:, COUNTRY]
    full = start + look + think(start + look)
    print(f"   (check: calculated again it is the same, largest difference {(full - word[:, 1]).abs().max():.4f})")
    alone = others(look)
    a = start + alone + think(start + alone)
    b = start + look + others(think(start + look))
    print(f"   only the thinker works on it {with_own(a - others(a)):.0%}, only the lookers {with_own(b - others(b)):.0%}, neither {with_own(start - others(start)):.0%}")

    print("C. What the lookers bring to the last word, read as words. Share where the highest is ...")
    languages = q["language"]["answer"]
    words = torch.cat([entries, answer, languages])
    table = model.lm_head.weight[words]
    table = table / table.norm(dim=-1, keepdim=True)
    own_row = torch.arange(many, device=device)
    print(f"   {'layer':8}{'untouched: own country':>24}{'own capital':>13}{'own language':>14}{'other':>8}{'frozen: own country':>26}{'own capital':>13}{'own language':>14}{'other':>8}{'strength':>10}")
    versions = []
    for given in (None, frozen(word, 1)):
        seen = held.clone()
        if given is not None:
            seen[:, :, COUNTRY] = given
        look_at, h, lines = last_word_only(seen), held[:, 0, -1], []
        for m in range(STAGES):
            out = layers[m].self_attn.o_proj(look_at(m, h).flatten(1))
            part = out - others(out)
            best = (part @ table.T).argmax(-1)
            kinds = [(words[best] == w[own_row]).float().mean().item() for w in (entries, answer, languages)]
            lines.append((*kinds, 1 - sum(kinds), part.norm(dim=-1).mean().item()))
            h = h + out
            h = h + layers[m].mlp(layers[m].post_attention_layernorm(h))
        versions.append(lines)
        end = share(model.lm_head(model.model.norm(h)), answer)
        print(f"   ({'untouched' if given is None else 'frozen, seen only by the last word'}: {end:.0%} right at the end)")
    for m in range(STAGES // 2, STAGES):
        u, f = versions[0][m], versions[1][m]
        print(f"   {m:<8}{u[0]:24.0%}{u[1]:13.0%}{u[2]:14.0%}{u[3]:8.0%}{f[0]:26.0%}{f[1]:13.0%}{f[2]:14.0%}{f[3]:8.0%}{f[4]:10.1f}")

    print("D. The own part of the last word, read as words. Highest is the own country / capital / language")
    print(f"   {'after':14}{'capital question':>22}{'river question':>22}")
    for p in range(2 * STAGES - 16, 2 * STAGES + 1):
        line = ""
        for k in ("capital", "river"):
            x = q[k]["steps"][:, p]
            best = ((x - others(x)) @ table.T).argmax(-1)
            line += f"{' / '.join(f'{(words[best] == w).float().mean().item():.0%}' for w in (entries, answer, languages)):>22}"
        print(f"   {'thinker' if p % 2 == 0 else 'lookers'} {(p - 1) // 2:<6}{line}")
    thoughts = q["capital"]["thoughts"]
    plain = others(thoughts).transpose(0, 1)
    late = range(STAGES - 8, STAGES)
    print("   Capitals still right when these thinkers lose their own part: " + ", ".join(f"{m}: {share(replace_thinkers(held, plain, [m]), answer):.0%}" for m in late))
    for start in late:
        said = replace_thinkers(held, plain, list(range(start, STAGES)))
        kinds = [share(said, w) for w in (answer, entries, languages)]
        print(f"   {start} and all after it: {kinds[0]:.0%} capital, {kinds[1]:.0%} country, {kinds[2]:.0%} language;  as many just before them: {share(replace_thinkers(held, plain, list(range(2 * start - STAGES, start))), answer):.0%} capital")


if __name__ == "__main__":
    main()
