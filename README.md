# ai-translator-lab

An open research project: can we translate what happens inside an AI into words?

Every number inside an open AI model can be read, and every calculation repeated. What is missing is the meaning. A single number may say nothing, while a combination of them might. We treat it like learning a language without knowing a single word: start somewhere and look for what repeats.

We try to work out our own approach rather than start from existing tools.

## Status

The setup works: we can run the model and read its internal numbers. First result: we found a combination of numbers inside the model that controls whether it writes English or German. Adding it turned 9 of 10 new English openings German; random pushes of the same size turned 0 of 100. This is a small test on one model, see the notes for its limits.

- First model: Qwen2.5-0.5B
- Language: Python with PyTorch
- [NOTES.md](NOTES.md): what we tried, including what failed
- [CLAUDE.md](CLAUDE.md): how the human and Claude work together
- `experiments/`: one script per experiment

## Setup

Needs Python 3.14 on Windows. An NVIDIA graphics card helps but is not required. Downloads about 3.6 GB.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B', local_dir='models/Qwen2.5-0.5B')"
.venv\Scripts\python.exe experiments/00_look_inside.py
```

## Before we say "we found something"

1. Could random numbers have given the same result?
2. Does it hold on examples we have not used yet?
3. If we change the thing we found, does the AI's behaviour change as expected?
