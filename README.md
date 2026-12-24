# ai-translator-lab

An open research project: can we translate what happens inside an AI into words?

Every number inside an open AI model can be read, and every calculation repeated. What is missing is the meaning. A single number may say nothing, while a combination of them might. We treat it like learning a language without knowing a single word: start somewhere and look for what repeats.

We try to work out our own approach rather than start from existing tools.

## Status

The setup works: we can run the model and read its internal numbers. Results so far, all small tests on one model:

- **Language:** a combination of numbers inside the model controls whether it writes English or German. Adding it turned 9 of 10 new English openings German; random pushes of the same size turned 0 of 100.
- **Topic:** with the language removed, a German sentence lands next to its English translation. A topic taken only from English sentences also changes what the model writes about in German (26 of 40 texts).
- **Found without being told:** treating the numbers as a system of equations, the maths found German and four topics from unlabelled sentences. The pieces add and subtract: a topic minus its language part, pushed into German writing, gave German text on that topic (33 of 40). We picked those sentences ourselves.
- **Ordinary text:** on Wikipedia sentences, the first try failed: fake ingredients could be named almost as well as real ones (83% vs 89% in a blind quiz). After fixing a flaw in how we averaged, real ones scored 100% and fakes 80%. Not yet tested: whether the model uses these ingredients.
- **Where an answer is decided:** swapping the model's inner numbers between two sentences shows that what decides the answer stays at the key word (such as "France") for a long time, and moves to the last word between stages 14 and 22 of 24. This shows where and when, not why.
- **What is handed over:** the key word passes on *which* country it is, not the finished answer. Numbers taken from Germany in a language question, placed in a capital question, make the model say "Berlin", not "German". The step that turns the country into an answer happens later, at the last word.
- **Inside the last step:** when the model names a capital, 3 of the 180 parts we scanned make most of the difference between one country and another. Two of them fetch the country from the key word; they do not bring the finished answer. The question ("capital" or "language") is already waiting at the last word. How the two are combined into "Paris" is still unknown.
- **Changing a fact:** partly. We solve equations for the weights of one part near the end, so that "France" leads to another country's capital while other countries and other topics stay the same. On new sentences the capital changed in 73%, and new topics (sport, climate, internet address, ...) stayed in 91%. But other cities changed too: asked for a port city or a city in the south, the model never gave its old answer again (36 cases). So what we changed is closer to "the city that goes with France" than to "the capital of France".
- **Not found yet:** who does what to whom. What we read follows the word order, although the model itself answers such questions correctly.

See the notes for details and limits.

- First model: Qwen2.5-0.5B
- Language: Python with PyTorch
- [NOTES.md](NOTES.md): what we tried, including what failed
- [CLAUDE.md](CLAUDE.md): how the human and Claude work together
- `experiments/`: one script per experiment
- `interface/`: a page to look inside while the model answers

## Setup

Needs Python 3.14 on Windows. An NVIDIA graphics card helps but is not required. Downloads about 3.6 GB.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B', local_dir='models/Qwen2.5-0.5B')"
.venv\Scripts\python.exe experiments/00_look_inside.py
```

## The interface

A small page to try it yourself. It runs only on your own computer.

```powershell
.venv\Scripts\python.exe interface/server.py
```

Then open http://localhost:8123. Write a prompt and see the answer, which words it depends on at each stage, and what happens when you replace a word inside the model. Explanations only appear for the one kind of question we have studied.

## Tests

Our tools have automated tests. Our findings do not: their pass/fail rules are written in each experiment before it runs.

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Before we say "we found something"

1. Could random numbers have given the same result?
2. Does it hold on examples we have not used yet?
3. If we change the thing we found, does the AI's behaviour change as expected?
