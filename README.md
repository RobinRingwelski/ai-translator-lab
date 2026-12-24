# ai-translator-lab

An open research project: can we translate what happens inside an AI into words?

Every number inside an open AI model can be read, and every calculation repeated. What is missing is the meaning. A single number may say nothing, while a combination of them might. We treat it like learning a language without knowing a single word: start somewhere and look for what repeats.

We try to work out our own approach rather than start from existing tools.

## Status

Just started. No experiments run and no findings yet.

- First model: Qwen2.5-0.5B
- Language: Python with PyTorch
- [NOTES.md](NOTES.md): what we tried, including what failed
- [CLAUDE.md](CLAUDE.md): how the human and Claude work together
- `experiments/`: one script per experiment

## Before we say "we found something"

1. Could random numbers have given the same result?
2. Does it hold on examples we have not used yet?
3. If we change the thing we found, does the AI's behaviour change as expected?
