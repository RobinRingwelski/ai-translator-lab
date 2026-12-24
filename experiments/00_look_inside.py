"""Check the setup: run the model and read the numbers inside it.

This is not an experiment. It only shows that we can see everything we need.

Run from the project folder:
    .venv/Scripts/python.exe experiments/00_look_inside.py
"""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-0.5B"
TEXT = "The capital of France is"

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
# float32 = ordinary 32-bit floats, like `float` in C#.
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()

print(f"Running on: {device}")
print(f"Weights (fixed numbers): {sum(p.numel() for p in model.parameters()):,}")

# The model does not see words. It sees tokens: pieces of text, each with an id.
inputs = tokenizer(TEXT, return_tensors="pt").to(device)
print(f"\nText:   {TEXT!r}")
print(f"Tokens: {[tokenizer.decode(i) for i in inputs.input_ids[0]]}")

with torch.no_grad():
    out = model(**inputs, output_hidden_states=True)
    again = model(**inputs, output_hidden_states=True)

# hidden_states[0] is the text turned into numbers, before any layer has run.
# hidden_states[n] is what the model is holding after layer n.
# Careful: the last one has also been through a final rescaling step, so its
# numbers cannot be compared directly with the earlier stages.
states = torch.stack(out.hidden_states)[:, 0]  # [stage, token, number]
stages, tokens, width = states.shape
print(f"\nStages: {stages} (the input, then one per layer)")
print(f"Numbers per token at each stage: {width}")
print(f"Numbers recorded for this one sentence: {states.numel():,}")
print(f"Same text gives the same numbers: {torch.equal(states, torch.stack(again.hidden_states)[:, 0])}")

print("\nFirst 6 numbers for the last token, at a few stages:")
for stage in range(0, stages, 6):
    print(f"  stage {stage:2}: " + " ".join(f"{x:8.3f}" for x in states[stage, -1, :6].tolist()))

print("\nWhat the model thinks comes next:")
best = out.logits[0, -1].softmax(-1).topk(5)
for p, i in zip(best.values.tolist(), best.indices.tolist()):
    print(f"  {p:6.1%}  {tokenizer.decode(i)!r}")

if device == "cuda":
    print(f"\nPeak graphics memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
