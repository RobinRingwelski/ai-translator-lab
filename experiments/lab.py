"""Shared tools: load the model, and record the numbers inside it."""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-0.5B"

sys.stdout.reconfigure(encoding="utf-8")
logging.disable_progress_bar()
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
START = tokenizer.convert_tokens_to_ids("<|endoftext|>")  # marks "a new text begins"


@torch.no_grad()
def record(texts):
    """What the model holds while reading each text: [text, stage, number].

    Averaged over the tokens of the text. The start marker is left out: it is
    the same for every text.
    """
    rows = [[START] + tokenizer(t).input_ids for t in texts]
    longest = max(map(len, rows))
    # Filler goes at the end, where it cannot affect the real tokens.
    ids = torch.tensor([r + [START] * (longest - len(r)) for r in rows], device=device)
    states = torch.stack(model.model(ids, output_hidden_states=True).hidden_states, 1)
    return torch.stack([states[i, :, 1 : len(r)].mean(1) for i, r in enumerate(rows)])
