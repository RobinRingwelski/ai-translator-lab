"""How well does the model know each language?

The same 20 sentences in six languages. For each sentence we ask: how surprised
was the model, in bits? Low surprise = it could predict the text well.

We compare the total for the WHOLE sentence, not the average per token, because
languages are cut into different numbers of tokens. The meaning is the same, so
the whole sentence is the fairer unit. It is still a rough comparison: some
languages simply need more words, and the translations are Claude's own.

Control: the same words in random order. If the model knows how the language
fits together, scrambled sentences must surprise it more.

Run from the project folder:
    .venv/Scripts/python.exe experiments/01_language_check.py
"""

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

from sentences import SENTENCES

MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-0.5B"
SHUFFLES = 5

# Beginnings for the model to continue, so a human can judge the writing.
OPENINGS = {
    "English": ["Last summer my family and I travelled to"],
    "German": [
        "Letzten Sommer bin ich mit meiner Familie nach",
        "Mein Großvater war ein Mann, der",
        "Die Hauptstadt von Deutschland ist",
    ],
    "French": ["L'été dernier, ma famille et moi sommes allés à"],
    "Spanish": ["El verano pasado, mi familia y yo viajamos a"],
    "Danish": ["Sidste sommer rejste min familie og jeg til"],
    "Chinese": ["去年夏天，我和家人去了"],
}

sys.stdout.reconfigure(encoding="utf-8")
logging.disable_progress_bar()
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
START = tokenizer.convert_tokens_to_ids("<|endoftext|>")  # marks "a new text begins"


@torch.no_grad()
def surprise(texts):
    """For each text: total surprise in bits, and its number of tokens.

    Texts are run side by side for speed. Shorter ones are filled up at the end,
    which is safe: the model only looks backwards, so filler cannot affect them.
    """
    rows = [[START] + tokenizer(t).input_ids for t in texts]
    longest = max(map(len, rows))
    ids = torch.tensor([r + [START] * (longest - len(r)) for r in rows], device=device)
    logp = model(ids).logits[:, :-1].log_softmax(-1)
    picked = logp.gather(2, ids[:, 1:, None])[..., 0]
    return [(-picked[i, : len(r) - 1].sum().item() / math.log(2), len(r) - 1) for i, r in enumerate(rows)]


def scramble(words, rng):
    """Same words, different order. The final full stop stays at the end."""
    end = words[-1][-1]
    words = words[:-1] + [words[-1][:-1]]
    mixed = words[:]
    while mixed == words:
        rng.shuffle(mixed)
    mixed[-1] += end
    return mixed


rng = random.Random(0)
real, mixed, tokens = {}, {}, {}
for lang, block in SENTENCES.items():
    join = "" if lang == "Chinese" else " "
    rows = [line.split() for line in block.splitlines()]
    assert len(rows) == 20, (lang, len(rows))
    scored = surprise([join.join(r) for r in rows])
    real[lang] = np.array([s for s, _ in scored])
    tokens[lang] = np.array([t for _, t in scored])
    mixed[lang] = np.array(
        [np.mean([b for b, _ in surprise([join.join(scramble(r, rng)) for _ in range(SHUFFLES)])]) for r in rows]
    )

# Redraw the 20 sentences many times to see how much the average depends on them.
draw = np.random.default_rng(0).integers(0, 20, (5000, 20))

print("Surprise per sentence in bits (lower = the model knows it better)\n")
print(f"{'':9}{'tokens':>7}{'bits':>7}{'vs English':>12}{'(95% range)':>15}{'scrambled':>11}{'real wins':>11}")
for lang in SENTENCES:
    ratio = real[lang].mean() / real["English"].mean()
    boot = real[lang][draw].mean(1) / real["English"][draw].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((real[lang] < mixed[lang]).sum())
    print(
        f"{lang:9}{tokens[lang].mean():7.1f}{real[lang].mean():7.1f}{ratio:11.2f}x"
        f"{f'{lo:.2f}-{hi:.2f}':>15}{mixed[lang].mean() / real[lang].mean():10.2f}x{f'{wins}/20':>11}"
    )

print("\nWhat the model writes (always taking its top guess):")
for lang, openings in OPENINGS.items():
    for text in openings:
        ids = tokenizer(text, return_tensors="pt").to(device)
        out = model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=START)
        new = tokenizer.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"\n[{lang}] {text} >>>{new}")
