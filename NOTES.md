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

**First experiment: German vs English (done)**

Question: is there a combination of internal numbers that means "German"?

The recipe: average the 896 numbers over 20 German sentences, subtract the average over the same sentences in English. One recipe per stage. (This way of finding a combination already exists.)

*Reading (`02_read_german.py`), tested on 20 new pairs*
- The recipe sorts 100% correctly at stages 1-24, and 95% at stage 0.
- That alone proves little. Random recipes typically get 62-88%, and the best 5% get 82-100%, highest in the late stages.
- Surprise, and against our first hunch: one single number, chosen on the first sentences, often does as well (100% at stages 2, 3 and 16-24).
- It is not just "not English". On a scale where English = 0 and German = 1, in the middle stages Danish lands near 0.8, French and Spanish at 0.5-0.6, and Chinese near 0.1.

*Pushing (`03_push_german.py`), tested on 10 new openings per language*

Setting chosen on 8 other openings: stage 6, strength 1 (the average German-English gap).

| Push, all the same size | English openings that turned German |
|---|---|
| None | 0 of 10 |
| German recipe | 9 of 10 |
| Random | 0 of 100 |
| Mixed-up labels | 0 of 100 |
| Best single number | 0 of 10 |

- Pushed backwards, 9 of 10 German openings continued in English; the other gave only digits. Random pushes: 0 of 100.
- So a single number can be enough to READ the language, but the one we tried was not enough to CHANGE it. The combination was.
- Too strong a push breaks it: at strength 4, most stages gave no German at all.

*What we can say:* at stage 6 of this model, this combination controls which language it writes in, on the openings we tried.

*Limits*
- One model, 10 openings per language, short continuations, always the top guess.
- Language is judged by counting small common words: 0 wrong and 4 unclear on 80 known sentences. The one "failure" was a multiple-choice text where the letter "A." counted as an English word.
- Only one single number was tried, at one stage. Others might work.
- The pushed German is clumsy, like the model's normal German.

**Ideas for later**
- Does the meaning survive the switch? Some pushed texts stayed on topic (war, old man and old woman). Not measured. If language can be removed, is what is left the meaning?
- How few numbers does the recipe need before the switch stops working?
- Does a stronger or different mix give Danish, which sits close to German?
