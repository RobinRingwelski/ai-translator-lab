"""Tests for the tool that changes the model's weights by solving equations."""

import pytest
import torch

from lab import device, layers, read, tokenizer
from rewrite import changed_weights, read_switches, smallest_change


def ids(*texts):
    return torch.tensor([tokenizer(t).input_ids for t in texts], device=device)


FRANCE, ITALY = "The capital city of France is called", "The capital city of Italy is called"


def test_the_smallest_change_solves_the_equations():
    torch.manual_seed(0)
    switches, wanted = torch.randn(5, 40, device=device), torch.randn(5, 7, device=device)
    change = smallest_change(switches, wanted)
    assert torch.allclose(switches @ change.T, wanted, atol=1e-3)
    # Adding anything the equations do not see makes it larger.
    unseen = torch.randn(7, 40, device=device)
    unseen -= unseen @ torch.linalg.pinv(switches) @ switches
    assert change.norm() < (change + unseen).norm()


def test_the_fast_way_gives_the_standard_answer_also_with_repeated_equations():
    torch.manual_seed(1)
    switches, wanted = torch.randn(30, 400, device=device), torch.randn(30, 9, device=device)
    switches[20:], wanted[20:] = switches[:10], wanted[:10]
    slow = (torch.linalg.pinv(switches.double(), rtol=1e-6) @ wanted.double()).T.float()
    assert torch.allclose(smallest_change(switches, wanted), slow, atol=1e-5)


def test_switches_times_weights_is_what_the_thinker_adds():
    seen = {}
    handle = layers[21].mlp.register_forward_hook(lambda _m, _a, out: seen.update(out=out[:, -1].clone()))
    switches = read_switches(ids(FRANCE, ITALY), [21], -1)[21]
    handle.remove()
    assert torch.allclose(switches @ layers[21].mlp.down_proj.weight.T, seen["out"], atol=1e-3)


def test_weights_are_changed_and_then_exactly_restored():
    before, weights = read(ids(FRANCE))[1], layers[21].mlp.down_proj.weight.clone()
    with changed_weights({21: torch.ones_like(weights)}):
        assert not torch.allclose(read(ids(FRANCE))[1], before)
    assert torch.equal(layers[21].mlp.down_proj.weight, weights)
    assert torch.equal(read(ids(FRANCE))[1], before)


def test_weights_are_restored_after_an_error():
    weights = layers[21].mlp.down_proj.weight.clone()
    with pytest.raises(RuntimeError), changed_weights({21: torch.ones_like(weights)}):
        raise RuntimeError
    assert torch.equal(layers[21].mlp.down_proj.weight, weights)
