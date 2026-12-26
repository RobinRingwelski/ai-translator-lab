# ai-translator-lab

An open research project: can we translate what happens inside an AI into words?

Every number inside an open AI model can be read, and every calculation repeated. What is missing is the meaning. A single number may say nothing, while a combination of them might. We treat it like learning a language without knowing a single word: start somewhere and look for what repeats.

We try to work out our own approach rather than start from existing tools.

## The long goal: from 0.06% to 100%

The AI we study has 116,736 small parts in its thinking steps. We have a description for 67 of them: **0.06%**. We want to see, slowly, how close to 100% we can get. If it cannot be done, that is a finding too.

| Where we stand (26 Dec 2026) | |
|---|---|
| Small parts with a description | 67 of 116,736 |
| of those, passed two blind tests | 30 |
| passed one blind test | 35 |
| checked on our own sentences only | 2 |
| Answers explained from start to end | 0 |

- **What we can do:** see where and when an answer forms, and change some of what the AI writes by pushing combinations of numbers.
- **What we cannot do:** say why it picks an answer. We know a few words of its language, but not the grammar.
- **How far naming parts one by one can take us:** probably to somewhere between a quarter and a half. Of 192 parts drawn at random in two rounds, we could describe about 29% in the first and 45% in the second (weighted to all parts, 37% together). To get further we need something else.
- **What looks more promising:** mixtures of all 896 numbers that a word holds. Halfway through the calculation, 23 of 32 such mixtures could be described, against 9 of 32 single parts. We do not know yet whether the AI uses them.
- **What the percentage leaves out:** a description says when a part switches on, not what it does to the answer. So the real test will be whether our descriptions can predict what the AI does. We have not measured that yet.

The reasoning, and when we would say "we cannot", is at the top of [NOTES.md](NOTES.md).

## Status

The setup works: we can run the model and read its internal numbers. Results so far, all small tests on one model:

- **Language:** a combination of numbers inside the model controls whether it writes English or German. Adding it turned 9 of 10 new English openings German; random pushes of the same size turned 0 of 100.
- **Topic:** with the language removed, a German sentence lands next to its English translation. A topic taken only from English sentences also changes what the model writes about in German (26 of 40 texts).
- **Found without being told:** treating the numbers as a system of equations, the maths found German and four topics from unlabelled sentences. The pieces add and subtract: a topic minus its language part, pushed into German writing, gave German text on that topic (33 of 40). We picked those sentences ourselves.
- **Ordinary text:** on Wikipedia sentences, the first try failed: fake ingredients could be named almost as well as real ones (83% vs 89% in a blind quiz). After fixing a flaw in how we averaged, real ones scored 100% and fakes 80%. Not yet tested: whether the model uses these ingredients.
- **Where an answer is decided:** swapping the model's inner numbers between two sentences shows that what decides the answer stays at the key word (such as "France") for a long time, and moves to the last word between stages 14 and 22 of 24. This shows where and when, not why.
- **What is handed over:** the key word passes on *which* country it is, not the finished answer. Numbers taken from Germany in a language question, placed in a capital question, make the model say "Berlin", not "German". The step that turns the country into an answer happens later, at the last word.
- **Inside the last step:** when the model names a capital, 3 of the 180 parts we scanned make most of the difference between one country and another. Two of them fetch the country from the key word; they do not bring the finished answer. The question ("capital" or "language") is already waiting at the last word. How the two are combined into "Paris" is still unknown.
- **Changing a fact:** we solve equations for the weights of one part near the end, so that "France" leads to another country's capital. When the equations also say what must stay the same, it works on sentences they have never seen: the capital changes in 55-81% of the cases, other cities of the country stay in 76-93%, and unrelated topics in about 92%. This shows a place where the answer can be changed, not that the fact is stored there. It is one kind of fact in one small model.
- **Ordinary sentences, 480 from Wikipedia:** few words decide an answer (3 or fewer in 87%). But capitals are not typical in timing: there the last word has what it needs around stage 22 of 24, in ordinary text around stage 14, spread from 1 to 23. Saying a word that was already in the text comes about 3 stages later than other content words. Other kinds of answers did not differ clearly.
- **Rare words need the late parts, common words hardly do:** we removed each of the 360 parts, one at a time, for 3000 answers. Four parts near the end (thinkers 19 to 22) stood out. First it looked like they matter for content (names, ordinary words) and not for grammar words. But content is also rarer. Comparing equally common words, most of that difference disappeared (7 points left), while rare words lose 13 to 14 points more than common ones, within content and within grammar words. All compared at about equal certainty.
- **A guess that failed:** we predicted that without these four parts the AI falls back to common words. It does when they give their average (85% of the changed answers are more common, and more so than after equal damage elsewhere). But when they give nothing at all, it does not. So the pull towards common words is in the average of these parts themselves, not in the AI without them.
- **A habit and something special:** we split what these four parts give into their average (the habit) and the rest, which differs per sentence (the special piece), and put in only one of them, on 2000 new sentences. The habit pulls towards common words. A rare answer keeps 58% of its chance with only the special piece and 17% with only the habit. For common answers it is the other way round (80% and 98%), but that half is weaker: with a habit built only from rare answers, the difference is 8 points and misses our bar of 10.
- **It holds in a second AI:** we repeated two findings on SmolLM2-360M, made by others, with rules fixed beforehand. Rare words rely more on late parts there too (18 points more with a fair average, 16 with nothing), and what those parts do on average also pushes towards common words.
- **The last thinker has the strongest habit:** tested on new sentences in both AIs. What it does on average pushes towards common words, at least twice as hard as any other single late thinker. But the larger claim we tested failed: in SmolLM2 it does only a third of the whole push (more than half in Qwen), and it does not clearly lift rare words with its special piece.
- **The last thinker also brakes:** the piece that differs per sentence holds common words back. At equal strength beforehand it lowers them clearly more where a rare word really came next than where a common one did, in both AIs. One of our four rules failed in Qwen: there the piece of another sentence brakes almost as much. So part of the brake is always on. Compared with no last thinker at all, common words do not end up lower: it mostly holds back its own habit.
- **Where is Paris?** Still open. After the first layer the word "France" has nearly everything it needs, even when taken from a sentence that has nothing to do with capitals, and the last word fetches it late (two AIs, one wording). We then thought that the late thinkers turn France into Paris. Tested with rules beforehand, on five kinds of facts, that does not hold: with two solved examples in front of the question most answers survive without the country-specific work of those thinkers (Qwen 87%, SmolLM2 74% on average). How much they matter depends strongly on the wording.
- **The word map:** in the AI's word list, France lies closer to Paris than to any other capital. When France goes in, that nearness is not used: we moved France as close to Berlin as it was to Paris, and the AI still said Paris and hardly ever Berlin (at most 6%). When the answer is read out, it does seem to help for capitals: without the France part of Paris's entry 76-90% of the capitals are lost, without an equally large random part 22-48%. The second half was checked afterwards. Two AIs, two wordings.
- **Paris's score, split:** what puts Paris ahead of the other capitals is about a quarter "France" (24-28%), which overlaps with Paris in the word list, and about three quarters Paris itself. What all countries share makes it a capital, but does not say which one. Rules fixed beforehand, true in two AIs and two wordings. Our guess that the lookers only bring France and the thinkers make Paris was wrong: 37-58% of "Paris itself" is brought by the lookers.
- **Opening the lookers:** three lookers, chosen on countries, each pass words on through a fixed table of numbers. Taken out of the sentence and fed US states we had never used, the tables give the state's own capital as the nearest in 58% (Qwen) and 49% (SmolLM2) of the cases, luck 3%. Before the table it cannot be read in the word (0% and 3%). Read out directly, the tables turn a name into what goes with it: Japan gives Japanese, Tokyo, Osaka, Fuji. In Qwen all our rules held, and without these lookers 97% of the state capitals are lost. SmolLM2 narrowly missed two rules (49% and 48%, the bar was 50%) and clearly missed a third: it spreads the work over more lookers.
- **A first translator reads the topic, not the next word.** What three lookers bring, read as 10 words, contains a rare new answer of the AI in only 2% of ordinary sentences (the bar was 25%). But where they speak loudest, 41% (Qwen) and 31% (SmolLM2) of the words read stand elsewhere in the same article, against 3% in another article. Rule fixed beforehand, true in two AIs.
- **The AI hardly uses that topic when it writes on.** Without it, the text keeps about 90% of its hold on its subject. With the topic of another text it moves 2 to 3 points towards that text (the bar was 5). Small, the same in both AIs, and not seen with random lookers.
- **A first page of a dictionary, only partly readable (Qwen):** five small cells per question carry much of the answer (switching them off takes away 64% of its chance in a new wording, against nothing for comparable cells). Names for those cells beat wrong names in a blind test (65% against 50%), but missed the bar we had set (75%), and only 8 of 45 cells had a name that held by itself.
- **Where a small cell switches on can often be put into words; what it does, less surely (Qwen):** on 50 new cells, blind judges recognised where a cell is on with 78% right (wrong names 49%, bar 75%), and what it does to the next word with 71% (wrong names 53%, below the bar of 75%). Only 10 of the 50 cells passed both.
- **One prompt, not explained by a list of cells (Qwen):** for "The cat sat on the" -> mat, the 30 most important small cells are needed (without them mat falls from 84% to 3%; equally active cells: 79%), but alone they bring back only 31% of its score. Much of what they do goes through later cells. Two of them clearly stand for "something to sit or lie on".
- **More names, just below our bar (Qwen):** of 108 new small parts, 35 have a description that holds by itself. Over all of them, right descriptions scored 72.5% and wrong ones 51.2%; we had asked for 75%, so we tested those 35 again on new texts. 30 passed a second time and are on the page. Many only say which word or subject is there, not why the AI gives its answer.
- **Most parts have no description that holds (Qwen):** of 96 parts drawn at random, 28 could be described in a blind test (29%, margin 18% to 39%). In the middle rounds it was only 2 of 32, but we noticed that afterwards, so we tested it again (next point).
- **The middle rounds are harder to read, but not unreadable (Qwen):** with 96 new parts, 15 of 48 in the middle could be described, against 25 of 48 elsewhere. Middle parts are also weaker, and compared with equally weak parts elsewhere the difference disappears. This round gave about 45% for all parts, so our first 29% was too low or a poor draw.
- **Named parts do not simply form a chain (Qwen):** we tested "sat" -> "after sitting" -> furniture words. The furniture part does push furniture words. The part for "sat" recognises sitting every time, but does practically nothing for the furniture part. The link in between just missed our bar.
- **Three parts that switch on together say no more than one (Qwen), as far as we can see:** right descriptions 75% for combinations, 73% for single parts, 67% for fake combinations. The differences can be luck. This is only one simple kind of combination.
- **Mixtures of all numbers are easier to read than single parts (Qwen):** we searched, without labels, for weighted sums of the 896 numbers a word holds after round 12, and kept those found in two separate sets of articles. Blind test: right descriptions 86% (wrong ones 50%), against 72% for single parts and 76% for fake mixtures. All rules were fixed beforehand. About half of the readable ones are simple, such as "the word of" or "a comma", and we have not tested whether the AI uses them.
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

Or with Docker Desktop (the model must be in `models/`, see Setup). This version uses the processor only: slower, but it leaves the graphics card free.

```powershell
docker compose up -d --build
```

Then open http://localhost:8123. The page is written for people who know nothing about AI. You start a sentence and watch the AI calculate the next word, round by round: the numbers of every word, its guess so far, and the few small parts we think we recognise. Afterwards you can change a word halfway, and read how little of this we understand so far.

## Another AI

`LAB_MODEL` chooses another folder in `models/`. Its measurements go to their own folder in `data/`. Only experiment 33 is made for this; many older ones use layer numbers of Qwen2.5-0.5B.

```powershell
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-360M', revision='f8027fd0eaeea54caa13c31d31b9fdc459c38b49', local_dir='models/SmolLM2-360M')"
$env:LAB_MODEL = "SmolLM2-360M"
.venv\Scripts\python.exe experiments/33_second_ai.py
Remove-Item Env:LAB_MODEL
```

## Tests

Our tools have automated tests. Our findings do not: their pass/fail rules are written in each experiment before it runs.

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Before we say "we found something"

1. Could random numbers have given the same result?
2. Does it hold on examples we have not used yet?
3. If we change the thing we found, does the AI's behaviour change as expected?
