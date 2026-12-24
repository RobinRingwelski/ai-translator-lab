"""Tests for taking the table of a looker out of the sentence."""

import importlib

import torch

from lab import STAGES, device, layers
from parts import HEADS, looker_adds

m = importlib.import_module("47_open_the_lookers")


def test_the_table_is_what_a_looker_really_does():
    """Let every looker see one single word. What it then adds must be what its table makes of that word."""
    x = torch.randn(4, 1, layers[0].self_attn.o_proj.weight.shape[0], generator=torch.Generator().manual_seed(0)).to(device)
    turn = m.model.model.rotary_emb(x, torch.zeros(1, 1, dtype=torch.long, device=device))
    for n in (0, STAGES - 3):
        seen = layers[n].input_layernorm(x)
        grab = []
        handle = layers[n].self_attn.o_proj.register_forward_pre_hook(lambda _m, a: grab.append(a[0][:, -1]))
        with torch.no_grad():
            layers[n].self_attn(seen, position_embeddings=turn, attention_mask=None)
        handle.remove()
        looks = grab[0].unflatten(-1, (HEADS, -1))[:, None].expand(-1, STAGES, -1, -1)
        size = (x[:, 0] ** 2).mean(-1, keepdim=True).add(layers[n].input_layernorm.variance_epsilon).sqrt()
        for h in (0, 5, HEADS - 1):
            real, table = looker_adds(looks, n, h), m.through(n, h, x[:, 0] / size).detach()
            assert torch.allclose(real - m.others(real), table - m.others(table), atol=1e-3), (n, h)


def test_nearest_finds_a_planted_translation_but_not_a_copy():
    g = torch.Generator().manual_seed(0)
    d = m.unit(torch.randn(12, 200, generator=g))
    t = m.unit(d + 0.8 * m.unit(torch.randn(12, 200, generator=g)))  # answers lie close to their words
    assert m.nearest_own(t + 3 * d, d, t) == 1
    for noise in (0.05, 0.3):  # a copy of the word with noise is not a translation: luck is 1 in 12
        copies = [m.nearest_own(d + noise * torch.randn(12, 200, generator=g), d, t) for _ in range(40)]
        assert sum(copies) / 40 < 0.16


def test_states_are_new():
    assert not set(m.STATES) & set(m.s.COUNTRIES) and len(set(m.STATES)) == 40


def test_nothing_changes_if_the_lookers_keep_their_own_part():
    q = m.look_at("state")
    assert len(q["words"]) >= 15
    chance = m.swap_parts(q["f"]["held"], q["looks"], q["thoughts"], [(STAGES - 3, 1), (STAGES - 2, 4)], [])
    assert torch.equal(chance.argmax(-1), q["f"]["answer"])
