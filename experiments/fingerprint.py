"""How much did each part help an answer? And: let such fingerprints form groups.

A fingerprint has one number per part at the last word: for each layer its 14
lookers, then its thinker. It says how much the log-chance of the answer drops
if the part does its usual (average) thing instead. Above 0 = it helped.

remove_each_part() really does that. fingerprints() only estimates it, and that
estimate turned out to be too poor to use (experiment 23).
"""

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from lab import STAGES, model, read
from parts import HEADS, SIZE, layers


def fingerprints(ids, usual_looks, usual_thoughts):
    """[sentence, part], the answers and their log-chances.

    One run back through the model tells how sensitive the answer is to every
    part. Sensitivity x (what it did - what it usually does) = the estimate.
    usual_looks: [layer, looker, number], usual_thoughts: [layer, number].
    """
    nudges, did, handles = {}, {}, []

    def add(kind, n, x):
        nudge = torch.zeros_like(x[:, -1], requires_grad=True)
        nudges[kind, n], did[kind, n] = nudge, x[:, -1].detach()
        return torch.cat([x[:, :-1], (x[:, -1] + nudge)[:, None]], 1)

    for n, layer in enumerate(layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, args, n=n: (add("look", n, args[0]), *args[1:])))
        handles.append(layer.mlp.register_forward_hook(lambda _m, _a, out, n=n: add("think", n, out)))
    try:
        with torch.enable_grad():
            chance = model(ids, use_cache=False, logits_to_keep=1).logits[:, -1].log_softmax(-1)
            best = chance.max(-1)
            slopes = dict(zip(nudges, torch.autograd.grad(best.values.sum(), list(nudges.values()))))
    finally:
        for h in handles:
            h.remove()
    out = []
    for n in range(STAGES):
        look = slopes["look", n] * (did["look", n] - usual_looks[n].flatten())
        out += [look.unflatten(-1, (HEADS, SIZE)).sum(-1), (slopes["think", n] * (did["think", n] - usual_thoughts[n])).sum(-1, keepdim=True)]
    return torch.cat(out, 1), best.indices, best.values.detach()


def last_word_only(held):
    """Returns look(n, h): what the lookers of layer n fetch when the last word holds h.

    When only the last word changes, earlier words cannot see it. So they are
    calculated once, and only the last word is calculated again.
    """
    many, _, length = held.shape[:3]
    turn = model.model.rotary_emb(held[:, 0], torch.arange(length, device=held.device)[None])
    before = tuple(t[:, :-1] for t in turn)
    now = tuple(t[:, -1:] for t in turn)
    split = lambda x: x.unflatten(-1, (-1, SIZE)).transpose(1, 2)
    earlier = []
    for n, layer in enumerate(layers):
        x, a = layer.input_layernorm(held[:, n, :-1]), layer.self_attn
        k = split(a.k_proj(x))
        earlier.append((apply_rotary_pos_emb(k, k, *before)[0], split(a.v_proj(x))))

    def look(n, h):
        """What the lookers of layer n fetch for the last word: [row, looker, number]. h may hold several versions of every sentence."""
        a, x = layers[n].self_attn, layers[n].input_layernorm(h)[:, None]
        q, k = apply_rotary_pos_emb(split(a.q_proj(x)), split(a.k_proj(x)), *now)
        times = len(h) // many
        k = torch.cat([earlier[n][0].repeat(times, 1, 1, 1), k], 2)
        v = torch.cat([earlier[n][1].repeat(times, 1, 1, 1), split(a.v_proj(x))], 2)
        groups = HEADS // k.shape[1]
        return scaled_dot_product_attention(q, repeat_kv(k, groups), repeat_kv(v, groups))[:, :, 0]

    return look


@torch.no_grad()
def replace_thinkers(held, thoughts, which):
    """The same as swap_parts(held, None, thoughts, [], which), but much faster. thoughts: [layer, number], the same for every sentence."""
    look = last_word_only(held)
    h = held[:, min(which), -1]
    for n in range(min(which), STAGES):
        h = h + layers[n].self_attn.o_proj(look(n, h).flatten(1))
        h = h + (thoughts[n] if n in which else layers[n].mlp(layers[n].post_attention_layernorm(h)))
    return model.lm_head(model.model.norm(h)).log_softmax(-1)


def steps_of(held, looks, thoughts):
    """What the last word holds between all steps: [sentence, 2 * layers + 1, number].

    Point 2n is before the lookers of layer n, point 2n + 1 before its thinker. The last point is after everything.
    """
    out = []
    for n in range(STAGES):
        h = held[:, n, -1]
        out += [h, h + (looks[:, n].flatten(1) @ layers[n].self_attn.o_proj.weight.T)]
    return torch.stack([*out, out[-1] + thoughts[:, -1]], 1).detach()


@torch.no_grad()
def carry_last(held, point, h):
    """The chances when the last word holds h from this point on. The earlier words stay as they are."""
    look = last_word_only(held)
    for p in range(point, 2 * STAGES):
        layer = layers[p // 2]
        h = h + (layer.mlp(layer.post_attention_layernorm(h)) if p % 2 else layer.self_attn.o_proj(look(p // 2, h).flatten(1)))
    return model.lm_head(model.model.norm(h)).log_softmax(-1)


@torch.no_grad()
def remove_each_part(ids, usual_looks, usual_thoughts):
    """Like fingerprints(), but by really replacing every part, one at a time."""
    held, chance = read(ids)
    best = chance.max(-1)
    many = len(ids)
    look = last_word_only(held)

    def finish(n, h):
        """From after layer n to the drop in the log-chance of the answer."""
        for m in range(n + 1, STAGES):
            h = h + layers[m].self_attn.o_proj(look(m, h).flatten(1))
            h = h + layers[m].mlp(layers[m].post_attention_layernorm(h))
        new = model.lm_head(model.model.norm(h)).log_softmax(-1)
        times = len(h) // many
        return (best.values.repeat(times) - new.gather(1, best.indices.repeat(times)[:, None])[:, 0]).view(times, many).T

    out = []
    for n, layer in enumerate(layers):
        h = held[:, n, -1]
        found = look(n, h)
        versions = found.repeat(HEADS, 1, 1, 1)  # one version per looker, with that looker at its usual
        versions[range(HEADS), :, range(HEADS)] = usual_looks[n][:, None]
        after = h + layer.self_attn.o_proj(versions.flatten(0, 1).flatten(1)).view(HEADS, many, -1)
        after = after.flatten(0, 1)
        after = after + layer.mlp(layer.post_attention_layernorm(after))
        quiet = h + layer.self_attn.o_proj(found.flatten(1)) + usual_thoughts[n]
        out.append(finish(n, torch.cat([after, quiet])))
    return torch.cat(out, 1), best.indices, best.values


def nearest(x, centres):
    return torch.cdist(x, centres).argmin(1)


def group(x, k, starts=10, seed=0):
    """Centres of k groups: every row belongs to the nearest centre, every centre is the middle of its rows."""
    g, best = torch.Generator().manual_seed(seed), None
    for _ in range(starts):
        # Begin with rows that lie far apart.
        centres = x[torch.randint(len(x), (1,), generator=g).to(x.device)]
        while len(centres) < k:
            away = torch.cdist(x, centres).amin(1) ** 2
            centres = torch.cat([centres, x[torch.multinomial(away.cpu(), 1, generator=g).to(x.device)]])
        for _ in range(100):
            mine = nearest(x, centres)
            new = torch.stack([x[mine == j].mean(0) if (mine == j).any() else centres[j] for j in range(k)])
            if torch.equal(new, centres):
                break
            centres = new
        error = (torch.cdist(x, centres).amin(1) ** 2).sum().item()
        if best is None or error < best[0]:
            best = error, centres
    return best[1]


def agreement(a, b):
    """How well two groupings of the same rows agree. 1 = the same, 0 = luck. Names of groups do not matter."""
    table = torch.zeros(int(a.max()) + 1, int(b.max()) + 1, dtype=torch.double)
    table.index_put_((a.cpu(), b.cpu()), torch.ones(len(a), dtype=torch.double), accumulate=True)
    pairs = lambda n: (n * (n - 1) / 2).sum().item()
    both, one, two, everything = pairs(table), pairs(table.sum(1)), pairs(table.sum(0)), pairs(torch.tensor([len(a)], dtype=torch.double))
    luck = one * two / everything
    return (both - luck) / ((one + two) / 2 - luck)
