"""Tests for looking at another AI: the switch, tokenizers that add a start marker, and the steps of 33.

The other AI is a tiny one with random weights, made here. Nothing is downloaded.
lab.py loads one model per process, so the tiny one gets its own process.
"""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import which_model

second = importlib.import_module("33_second_ai")
ROOT = Path(__file__).resolve().parent.parent
WORDS = [a + b for a in "bcdfghklmnprstvz" for b in ("aba", "ebe", "ibi", "obo", "ubu")]


def make_tiny(folder, adds_start):
    """A random model with another number of layers, lookers and numbers, and an explicit looker size."""
    start = "<s>" if adds_start else "<|endoftext|>"
    vocab = {w: i for i, w in enumerate([start, "<unk>", "a", *(f"Ġ{w}" for w in WORDS), *WORDS])}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    if adds_start:
        t.post_processor = processors.TemplateProcessing(single=f"{start} $A", pair=f"{start} $A $B", special_tokens=[(start, 0)])
    names = dict(bos_token=start, eos_token=start) if adds_start else {}
    PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", **names).save_pretrained(folder)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocab), hidden_size=30, intermediate_size=40, num_hidden_layers=12, num_attention_heads=3,
        num_key_value_heads=1, head_dim=8, bos_token_id=0, eos_token_id=0, tie_word_embeddings=True, initializer_range=0.2)).save_pretrained(folder)


def run(code, model):
    code = "import sys; sys.path[:0] = ['experiments', 'tests']\n" + code
    env = {**os.environ, "LAB_MODEL": str(model), "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1"}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)


@pytest.fixture(scope="module", params=[True, False], ids=["adds a start marker", "adds nothing"])
def tiny(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models") / f"tiny-test-{'start' if request.param else 'plain'}"
    make_tiny(folder, request.param)
    yield folder, request.param
    saves = ROOT / "data" / folder.name  # made by which_model.py
    if saves.is_dir():
        for f in saves.iterdir():
            f.unlink()
        saves.rmdir()


# --- The switch

def where(value):
    env = {k: v for k, v in os.environ.items() if k != "LAB_MODEL"} | ({} if value is None else {"LAB_MODEL": value})
    code = "import sys; sys.path.insert(0, 'experiments'); import which_model as w; print(w.MODEL, w.SAVES, sep='\\n')"
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env, check=True).stdout.splitlines()


@pytest.mark.parametrize("value", [None, "", "Qwen2.5-0.5B"])
def test_without_the_switch_nothing_moves(value):
    assert where(value) == [str(ROOT / "models" / "Qwen2.5-0.5B"), str(ROOT / "data")]


def test_another_model_saves_in_its_own_folder(tiny):
    folder, _ = tiny
    assert where(str(folder)) == [str(folder), str(ROOT / "data" / folder.name)]


def test_a_missing_model_is_an_error_and_not_a_download():
    result = run("import lab", ROOT / "models" / which_model.DEFAULT / "not-there")
    (ROOT / "data" / "not-there").rmdir()
    assert result.returncode and "There is no model in" in result.stderr


# --- The tools on another model

def test_tools_on_another_model(tiny):
    folder, adds_start = tiny
    result = run(f"""
import importlib, torch, lab, parts
t = lab.tokenizer
assert lab.START == 0 and lab.LEAD == ([0] if {adds_start} else [])
assert len(t(" bibi").input_ids) == 1 and t.decode(t(" bibi").input_ids) == " bibi"
assert t("baba bebe").input_ids == t("baba bebe", add_special_tokens=False).input_ids
assert t(["baba bebe"] * 2).input_ids == [t("baba bebe").input_ids] * 2
assert (lab.STAGES, parts.HEADS, parts.SIZE) == (12, 3, 8)

# record() puts the marker in front exactly once
text = "baba bebe bibi"
by_hand = lab.model.model(torch.tensor([[0, *t(text).input_ids]]), output_hidden_states=True).hidden_states
assert torch.allclose(lab.record([text], "last")[0], torch.stack(by_hand, 1)[0, :, -1], atol=1e-5)
assert torch.allclose(lab.record_stage([text], 5), lab.record([text])[:, 5], atol=1e-5)
assert len(lab.write([text, "baba"], 5, torch.zeros(2, 30), 3)) == 2

second = importlib.import_module("33_second_ai")
second.check_tools(lab, parts, torch.tensor([t(text).input_ids, t("bobo bubu caba").input_ids]))
""", folder)
    assert result.returncode == 0, result.stderr


def test_the_check_notices_a_model_our_tools_do_not_fit(tiny):
    """This one makes the numbers of the words larger before the first layer, as some models do."""
    result = run("""
import importlib, torch, lab, parts
lab.model.model.register_forward_pre_hook(
    lambda m, a, k: (a, {**k, "input_ids": None, "inputs_embeds": 5 * (m.embed_tokens(a[0] if a else k["input_ids"]) if k.get("inputs_embeds") is None else k["inputs_embeds"])}) , with_kwargs=True)
importlib.import_module("33_second_ai").check_tools(lab, parts, torch.tensor([[3, 4, 5], [6, 7, 8]]))
""", tiny[0])
    assert "STOP: carrying on" in result.stderr, result.stderr


def test_33_runs_from_start_to_end_on_another_model(tiny):
    """With made-up sentences and a random model. It checks that the steps fit together; the outcome means nothing."""
    folder, adds_start = tiny
    result = run(f"""
import importlib, random, torch
from test_second_ai import WORDS
rng = random.Random(0)
text = importlib.import_module("08_ordinary_text")
text.sentences = lambda: [(i, " ".join(rng.choices(WORDS, [1 / (n + 1) ** 2 for n in range(80)], k=20))) for i in range(900)]
second = importlib.import_module("33_second_ai")
second.SENTENCES, second.LEAST, second.RARE, second.COMMON = 100, 1, 1.5, 1.5
import lab
sets, common = second.sentences_for(lab)
assert [len(v) for v in sets.values()] == [100] * 3
rows = sum(sets.values(), [])
extra = len(lab.LEAD)
assert min(map(len, rows)) == 12 + extra and max(map(len, rows)) == 19 + extra
assert all((r[0] == 0) == {adds_start} and 0 not in r[1:] for r in rows)
assert common[0] == 0  # the marker is not counted
second.measure()
s = torch.load(second.SAVED, weights_only=False)
assert s["judge"]["lost"].shape == (100, 6, 2) and s["model"] == {folder.name!r}
second.report()
""", folder)
    assert result.returncode == 0, result.stderr
    assert "-> A." in result.stdout and "-> B." in result.stdout and "the method" not in result.stdout


# --- Choosing and judging, on made-up measurements

def made_up(group, points, fillings=(0, 1), seed=0, many=600):
    """Rare answers lose this much more in one group of late layers, in these fillings. The rest is noise."""
    g = torch.Generator().manual_seed(seed)
    common = torch.randint(0, 2, (many,), generator=g) * 2.0 + 2  # 100 or 10,000 times
    lost = 0.1 * torch.randn(many, 16, 2, generator=g)
    for f in fillings:
        lost[:, group : group + 4, f] += points * (common == 2)[:, None]
    return {"sure": torch.rand(many, generator=g), "common": common, "lost": lost}


def test_the_planted_group_is_found_and_holds_on_the_other_set():
    assert second.choose_group(second.rare_minus_common(made_up(5, 0.2))) == 5
    assert second.rule_a(second.four(second.rare_minus_common(made_up(5, 0.2, seed=1)))[:, 5])


def test_a_difference_in_one_filling_only_does_not_count():
    s = made_up(3, 0.5, fillings=[0])
    s["lost"][:, 9:13] += 0.15 * (s["common"] == 2)[:, None, None]
    assert second.choose_group(second.rare_minus_common(s)) == 9
    assert not second.rule_a(second.four(second.rare_minus_common(made_up(3, 0.5, fillings=[0])))[:, 3])


def test_noise_does_not_pass():
    for seed in range(5):
        chosen = second.choose_group(second.rare_minus_common(made_up(0, 0, seed=seed)))
        assert not second.rule_a(second.four(second.rare_minus_common(made_up(0, 0, seed=100 + seed)))[:, chosen])


def test_pairs_are_fair():
    s = made_up(0, 0)
    pairs = second.pairs_of(s["sure"], s["common"])
    assert len(pairs) > 100 and len(pairs.unique()) == pairs.numel()  # every answer once
    assert ((s["sure"][pairs[:, 0]] - s["sure"][pairs[:, 1]]).abs() <= 0.10).all()
    assert (s["common"][pairs[:, 1]] - s["common"][pairs[:, 0]] >= 1).all()


def test_the_other_groups_are_those_of_30_and_never_overlap():
    assert second.other_groups(19, 24) == [3, 7, 11, 15]
    for stages in (16, 24, 32):
        for first in second.late_layers(stages)[:-3]:
            layers = [n for g in [first, *second.other_groups(first, stages)] for n in range(g, g + 4)]
            assert len(set(layers)) == len(layers) and min(layers) >= 3 and max(layers) < stages


def test_rule_b():
    assert second.rule_b({3: 0.0, 7: 0.2, 19: 0.55}, 19)
    assert not second.rule_b({3: 0.0, 7: 0.3, 19: 0.55}, 19)  # not twice as much
    assert not second.rule_b({3: 0.0, 7: 0.0, 19: 0.19}, 19)  # too little
