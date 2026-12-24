"""Change what the model has stored, by solving equations for its weights.

The last step of a thinker is: switches (4864 numbers) x weights = what it adds.
Record the switches, say what it should add instead, and solve for the weights.
"""

from contextlib import contextmanager

import torch

from lab import layers, model


@torch.no_grad()
def read_switches(ids, which, place):
    """The switches of these thinkers at one place in each sentence: {layer: [sentence, switch]}"""
    seen, handles = {}, []
    rows = torch.arange(len(ids), device=ids.device)
    for n in which:
        handles.append(layers[n].mlp.down_proj.register_forward_pre_hook(
            lambda _m, args, n=n: seen.__setitem__(n, args[0][rows, place].clone())))
    try:
        model(ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return seen


@torch.no_grad()
def smallest_change(switches, wanted):
    """The smallest change of the weights so that switches x change = wanted, one equation per row."""
    # Double precision: the equations can be nearly the same as each other.
    s, w = switches.double(), wanted.double()
    # Work in the small table equations x equations. Much faster than the 4864 switches.
    size, way = torch.linalg.eigh(s @ s.T)
    use = size > size[-1] * 1e-12  # leave out equations that only repeat others
    way = way[:, use]
    return (s.T @ (way @ ((way.T @ w) / size[use, None]))).T.float()


@contextmanager
def changed_weights(changes):
    """Add changes to the thinkers' weights, and always put the originals back."""
    kept = {n: layers[n].mlp.down_proj.weight.detach().clone() for n in changes}
    try:
        with torch.no_grad():
            for n, change in changes.items():
                layers[n].mlp.down_proj.weight += change
        yield
    finally:
        with torch.no_grad():
            for n, weight in kept.items():
                layers[n].mlp.down_proj.weight.copy_(weight)
