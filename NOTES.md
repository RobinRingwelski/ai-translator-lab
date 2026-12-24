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

**Language check (`experiments/01_language_check.py`)**

Same 20 everyday sentences in six languages. Surprise in bits per sentence; lower means the model knows the language better.

| Language | Bits | vs English | 95% range | Scrambled word order |
|---|---|---|---|---|
| English | 39.3 | 1.00x | - | 2.45x worse |
| Chinese | 45.1 | 1.15x | 1.09-1.21 | 1.73x worse |
| Spanish | 55.6 | 1.41x | 1.34-1.49 | 1.89x worse |
| French | 56.5 | 1.44x | 1.33-1.55 | 2.00x worse |
| German | 61.0 | 1.55x | 1.46-1.65 | 1.74x worse |
| Danish | 98.3 | 2.50x | 2.35-2.67 | 1.20x worse |

- German is close to French and Spanish. Scrambling hurt all 20 German sentences, so the model knows German word order, not just German words.
- Danish is clearly weak. Do not use it with this model.
- Surprise: the model reads German much better than it writes it. Its German loops and has grammar mistakes, and it gave Berlin 1.5 million inhabitants (far too few).
- Limits: only 20 simple sentences, translated by Claude and not checked by a native speaker. Languages need different numbers of words, so small differences between them mean little. Always taking the top guess also encourages loops.
- Decision: use German vs English, because the human reads German and can judge the output.

**First experiment (planned, not run)**
- Question: is there a combination of internal numbers that separates German from English text with the same meaning?
- Check 1: does it beat random combinations?
- Check 2: does it work on sentences we have not used?
- Check 3: if we push that combination up or down, does the model switch language?

**Ideas for later**
- None yet.
