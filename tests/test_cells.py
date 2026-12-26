"""Tests for the small cells inside the thinkers."""

import importlib

import pytest
import torch

from lab import STAGES, device, layers, model, read, tokenizer

m = importlib.import_module("53_a_dictionary_of_cells")
IDS = m.rows_of(["The capital of France is"])[0]


@pytest.fixture(scope="module")
def looked():
    return m.cells_at_last(IDS, slopes=True)


def test_the_cells_make_the_thinker(looked):
    """What all cells add together must be exactly what the thinker gives."""
    from parts import read_parts
    thoughts = read_parts(torch.tensor([IDS], device=device))[1][0]
    for n in (0, 10, STAGES - 1):
        assert torch.allclose(layers[n].mlp.down_proj.weight.detach() @ looked[0][n], thoughts[n], atol=1e-3)


def test_looking_changes_nothing(looked):
    assert torch.allclose(looked[1].exp(), read(torch.tensor([IDS], device=device))[1][0].exp(), atol=1e-5)


def test_a_cell_given_its_own_value_changes_nothing_and_versions_do_not_mix(looked):
    got, chance, _ = looked
    far = {(n, c): 0.0 for n in range(STAGES) for c in got[n].abs().topk(50).indices.tolist()}
    out = m.with_cells(IDS, [{(5, 7): got[5, 7]}, far, {}])
    assert torch.allclose(out[0].exp(), chance.exp(), atol=1e-4) and torch.allclose(out[2].exp(), chance.exp(), atol=1e-4)
    assert (out[1].exp() - chance.exp()).abs().max() > 0.05


def test_the_estimate_is_right_for_a_small_change(looked):
    got, chance, slopes = looked
    n, c = divmod((got * slopes).abs().argmax().item(), got.shape[1])
    step = 0.02 * got[n, c].item()
    real = m.with_cells(IDS, [{(n, c): got[n, c] + step}])[0].max() - chance.max()
    assert real.item() == pytest.approx(step * slopes[n, c].item(), rel=0.15, abs=1e-3)


def test_values_over_text_belong_to_the_right_cell_and_place(looked):
    rows = m.rows_of(["The dog is old and very tired today.", "The capital of France is"])
    cells = [(20, 5), (3, 9), (20, 2)]
    values, places = m.over_text(rows, cells)
    at = places.index((1, len(IDS) - 1))
    assert torch.allclose(values[at], torch.stack([looked[0][x].cpu() for x in cells]), atol=1e-3)
    assert len(places) == len(values) == sum(len(r) - 2 for r in rows)
    average = m.over_text(rows).cpu()
    assert torch.allclose(torch.stack([average[x] for x in cells]), values.mean(0), atol=1e-3)
