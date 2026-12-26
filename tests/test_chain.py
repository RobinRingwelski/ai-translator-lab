"""Tests for following a chain of cells (60). They check the tools, on sentences that are not judged, never a finding."""

import importlib

import pytest
import torch

from lab import layers, model

m = importlib.import_module("60_follow_the_chain")
b = m.b
LAST, EARLY = -1, 3


@pytest.fixture(scope="module")
def seen():
    ids = b.rows_of(("The capital of France is",))[0]
    return ids, m.real_run(ids)


def moved(ids, real, changes, watch, **held):
    return m.run(ids, real, [{}, changes], [watch], **held)[0][:, 0].diff().item()


def test_every_pair_differs_in_one_piece_and_is_new():
    old = importlib.import_module("55b_furniture_cells")
    used = set(old.SIT + old.OTHER + old.m.CURVE + [t for q in b.QUESTIONS for t in q])
    some = m.pairs(m.SIT) + m.pairs(m.LIE)
    texts = [t for p in some for t in p[:2]]
    assert len(m.SIT) == 16 and len(m.LIE) == 12
    assert len(set(texts)) == len(texts) and not set(texts) & used
    for one, two, at in some:
        a, z = b.rows_of((one, two))
        assert len(a) == len(z) and [i for i in range(len(a)) if a[i] != z[i]] == [at]
        assert one.endswith(" on the")


def test_an_untouched_run_is_the_real_run(seen):
    ids, real = seen
    values, chance = m.run(ids, real, [{}], [(19, 1111, LAST), (16, 5, EARLY)])
    got, normal, _ = b.cells_at_last(ids)
    assert values[0, 0].item() == pytest.approx(got[19, 1111].item(), abs=1e-3)
    assert values[0, 1].item() == pytest.approx(real["cells"][16][EARLY, 5].item(), abs=1e-3)
    assert torch.allclose(chance[0].exp(), normal.exp(), atol=1e-3)


def test_same_layer_never_and_earlier_words_never(seen):
    """The correction of the guess: no way from one cell of layer 16 to another, at the same or at a later word."""
    ids, real = seen
    for at in (EARLY, LAST):
        big = {(16, 4827, at): 50.0}
        for watch in ((16, 1411, EARLY), (16, 1411, LAST)):
            assert abs(moved(ids, real, big, watch)) < 1e-4
    assert abs(moved(ids, real, {(16, 4827, LAST): 50.0}, (19, 1111, EARLY))) < 1e-4
    assert abs(moved(ids, real, {(16, 4827, EARLY): 50.0}, (19, 1111, LAST))) > 1e-3


def test_across_words_only_through_lookers(seen):
    ids, real = seen
    big, watch = {(16, 4827, EARLY): 50.0}, (19, 1111, LAST)
    assert abs(moved(ids, real, big, watch, lookers=m.AFTER16)) < 1e-4
    assert abs(moved(ids, real, big, watch, thinkers=m.AFTER16)) > 1e-3


def test_direct_push_is_what_we_get_by_hand(seen):
    """Everything in between held: the pattern of the cell is just added to what layer 19 reads."""
    ids, real = seen
    caught = {}
    handle = layers[19].post_attention_layernorm.register_forward_pre_hook(lambda _m, a: caught.__setitem__(0, a[0][0, -1].detach()))
    try:
        model(torch.tensor([ids], device=m.device), use_cache=False)
    finally:
        handle.remove()
    by = 7.0
    before = real["cells"][16][LAST, 1411].item()
    def cell(x):
        x, mlp = layers[19].post_attention_layernorm(x), layers[19].mlp
        return (mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))[1111].item()
    with torch.no_grad():
        expected = cell(caught[0] + by * layers[16].mlp.down_proj.weight[:, 1411]) - cell(caught[0])
    got = moved(ids, real, {(16, 1411, LAST): before + by}, (19, 1111, LAST), lookers=m.AFTER16, thinkers=m.AFTER16)
    assert abs(expected) > 1e-3 and got == pytest.approx(expected, abs=1e-3)


def test_versions_do_not_mix(seen):
    ids, real = seen
    one, two = {(16, 1411, LAST): 9.0}, {(10, 7, EARLY): -9.0}
    watch = [(19, 1111, LAST)]
    together = m.run(ids, real, [one, {}, two], watch)[0][:, 0]
    alone = [m.run(ids, real, [x], watch)[0][0, 0] for x in (one, {}, two)]
    assert torch.allclose(together, torch.stack(alone), atol=1e-3)


def test_rivals_are_the_closest_on_average_and_push_exactly_as_hard():
    changes = torch.randn(5, 4864, generator=torch.Generator().manual_seed(1))
    size = m.pattern_size(16)
    some = m.rivals(16, 1411, changes)
    cells = [c for c, _ in some]
    assert len(set(cells)) == m.DRAWS and not set(cells) & {4827, 1411}
    push = changes.abs().mean(0) * size
    away = (push - push[1411]).abs()
    away[[4827, 1411]] = float("inf")
    assert away[cells].max() <= away[[c for c in range(4864) if c not in set(cells)]].min()
    changes[0, cells[0]] = 0.0  # silent in this pair: it takes its average direction, and still pushes as hard
    by, silent = m.stretched(16, 1411, changes[0], some)
    wanted = (changes[0, 1411].abs() * size[1411]).item()
    assert by[0] * some[0][1] > 0 and silent >= 1
    for (c, _), x in zip(some, by):
        assert abs(x) * size[c].item() == pytest.approx(wanted, rel=1e-4)
        if abs(changes[0, c]) * size[c] >= m.SILENT * wanted:
            assert x * changes[0, c] > 0


def test_every_pair_gets_the_same_rivals_and_a_planted_twin_is_no_worse():
    """Unrelated sentences. The named cell itself is planted among its rivals: it must do exactly as well."""
    some = m.pairs([("The capital city of {} is", "France", "Spain"), ("We {} the old house in", "bought", "painted")])
    usual = torch.zeros(len(layers), 4864)
    values = m.first_pass(some)
    chosen = m.choose(values[:1], values[1:], usual)
    chosen["link 2", "off"][7] = (1411, 1.0)
    out = [m.one_pair(*p, usual, chosen) for p in some]
    for name in ("link 1", "link 2", "link 3"):
        for way in ("off", "in"):
            assert out[0]["used", name, way] == out[1]["used", name, way]
            assert [c for _, c in out[0]["used", name, way][1:]] == [c for c, _ in chosen[name, way]]
    x = torch.stack([p["link 2"]["off"]["all"] for p in out])
    assert x[:, 0].abs().min() > 1e-3 and torch.allclose(x[:, 0], x[:, 8], atol=1e-3)


def test_a_consistent_rival_stops_a_link_but_scattered_oddities_do_not():
    gap = torch.linspace(4, 6, 16)
    fixed = torch.zeros(16, m.DRAWS)
    fixed[:, 7] = gap * 0.4
    scattered = torch.zeros(16, m.DRAWS)
    scattered[range(16), range(16)] = gap * 0.4  # the same oddities, but a different draw in every pair
    assert not m.verdict(gap * 0.3, fixed, gap)["true"]
    assert m.verdict(gap * 0.3, scattered, gap)["true"]


def test_share_of_a_known_link_and_of_none():
    gap = torch.tensor([4.0, 6.0, 5.0, 5.0])
    luck = torch.zeros(4, m.DRAWS) + torch.linspace(-0.02, 0.02, m.DRAWS)
    good = m.verdict(gap * 0.3, luck, gap)
    assert good["share"] == pytest.approx(0.3) and good["true"]
    assert not m.verdict(gap * 0.05, luck, gap)["true"]  # beats luck but too small
    loud = luck.clone()
    loud[:, 3] = gap * 0.4
    assert not m.verdict(gap * 0.3, loud, gap)["true"]  # one comparison does better
    assert m.verdict(gap * 0.3, luck, torch.tensor([4.0, -6.0, 1.0, 0.5]))["true"] is None  # no difference to explain


def test_a_cell_that_is_on_when_its_number_goes_down():
    """16/4827 is on below its middle: a large negative number after sitting means MORE on."""
    signs = torch.load(m.SAVES / "cells_55.pt")["signs"]
    assert m.DIRECTION == {c: signs[c] for c in m.NAMED}
    some = [{"on": {m.VERB: [-15.0, 0.1], m.FURNITURE: [11.0, 1.0]}}]
    assert m.more_on(m.VERB, some).item() == pytest.approx(15.1)
    assert m.more_on(m.FURNITURE, some).item() == pytest.approx(10.0)
