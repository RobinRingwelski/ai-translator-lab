# Notes

Newest first. Failures included.

## 2026-12-24: Project start

**Decided**
- The goal is a translator: from patterns of numbers inside a model to words.
- We develop the ideas ourselves instead of starting from published methods.
- Python with PyTorch. First model: Qwen2.5-0.5B, because it is small and handles many languages.

**Setup check (done, not an experiment)**
- `experiments/00_look_inside.py` runs the model on the graphics card, using 1.86 GB of its 4 GB.
- The model has 494,032,768 weights (fixed numbers) in 24 layers.
- While reading, it holds 896 numbers per token at each of 25 stages (the input, then one per layer). A 5-token sentence gives 112,000 numbers.
- The same text gave exactly the same numbers twice, so differences between texts are not random jitter.
- For "The capital of France is", its top guess is " Paris" at 31.6%.
- Watch out: the last stage has been through an extra rescaling step. Do not compare its numbers directly with earlier stages.

**First experiment (planned, not run)**
- Question: is there a combination of internal numbers that separates French from English text with the same meaning?
- Check 1: does it beat random combinations?
- Check 2: does it work on sentences we have not used?
- Check 3: if we push that combination up or down, does the model switch language?

**Ideas for later**
- None yet.
