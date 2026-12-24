"""Look at, and swap, the separate parts that work at the LAST word.

Each layer has "lookers" (attention heads; 14 in Qwen2.5-0.5B), which fetch
information from earlier words, and one "thinker" (the MLP), which works on what a word holds.
"""

import torch

from lab import STAGES, carry_on, model

layers = model.model.layers
HEADS = model.config.num_attention_heads
SIZE = getattr(model.config, "head_dim", None) or model.config.hidden_size // HEADS  # numbers per looker


@torch.no_grad()
def read_parts(ids):
    """What each part produced at the last word: lookers [sentence, layer, looker, number], thinkers [sentence, layer, number]"""
    looks, thoughts, handles = [None] * STAGES, [None] * STAGES, []
    for n, layer in enumerate(layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda _m, args, n=n: looks.__setitem__(n, args[0][:, -1].unflatten(-1, (HEADS, SIZE)).clone())))
        handles.append(layer.mlp.register_forward_hook(
            lambda _m, _a, out, n=n: thoughts.__setitem__(n, out[:, -1].clone())))
    try:
        model(ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(looks, 1), torch.stack(thoughts, 1)


def looker_adds(looks, layer, looker):
    """What one looker adds to the numbers the last word holds: [sentence, 896]"""
    weight = layers[layer].self_attn.o_proj.weight[:, looker * SIZE : (looker + 1) * SIZE]
    return (looks[:, layer, looker] @ weight.T).detach()


def swap_parts(held, looks, thoughts, lookers, thinkers):
    """The chances when these parts, at the last word, give what is in looks and thoughts instead.

    lookers: list of (layer, looker). thinkers: list of layers. All else runs as usual.
    """
    first = min([layer for layer, _ in lookers] + list(thinkers), default=0)
    handles = []

    def change_look(layer, which):
        def hook(_m, args):
            new = args[0].clone()
            last = new[:, -1].unflatten(-1, (HEADS, SIZE)).clone()
            last[:, which] = looks[:, layer, which]
            new[:, -1] = last.flatten(1)
            return (new, *args[1:])
        return hook

    def change_thought(layer):
        def hook(_m, _args, out):
            new = out.clone()
            new[:, -1] = thoughts[:, layer]
            return new
        return hook

    for layer in sorted({layer for layer, _ in lookers}):
        which = [h for x, h in lookers if x == layer]
        handles.append(layers[layer].self_attn.o_proj.register_forward_pre_hook(change_look(layer, which)))
    for layer in thinkers:
        handles.append(layers[layer].mlp.register_forward_hook(change_thought(layer)))
    try:
        return carry_on(held[:, first], first)
    finally:
        for h in handles:
            h.remove()
