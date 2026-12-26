# Notes

Failures included. The long goal and the score come first, then the experiments in the order we did them.

## The long goal: from 0.06% to 100%

Set by the human on 26 Dec 2026: slowly try to understand all of it. If that turns out not to be possible, that is a finding too. It is an experiment.

**Where we stand (Qwen2.5-0.5B, 26 Dec 2026)**

| What we count | Now | Of |
|---|---|---|
| Small cells with a description on the page | 67 (0.057%) | 116,736 |
| ... of those, passed two blind tests | 30 (0.026%) | 116,736 |
| ... passed one blind test | 35 | |
| ... checked on our own sentences only | 2 | |
| Answers we can explain from start to end | 0 | |

- We can often see WHERE and WHEN an answer forms. We cannot say WHY the AI picks it.
- The first idea holds in part: combinations of numbers do carry meaning (German, topics), and pushing them changes what the AI writes. We cannot read the system as a whole.
- We have some words, but not the grammar: single cells, not how they work together.

**Why the 0.06% is not enough as a score**
- A name says when a cell is on. It does not say what the cell does to the answer. With 100% named we could still be unable to explain one answer.
- It counts only the cells in the thinkers. The 336 lookers (24 layers of 14) are not in it, and neither are combinations.
- So we keep two scores: how many cells have a tested name, and how much of what the AI does we can predict from our descriptions alone, written down before looking. The second has not been measured yet. The 31% of 55 is NOT that score: it is what comes back when 30 cells work alone, not what we understand.

**What we know about getting to 100%**
- One by one is slow: 57 and 58 tried 120 cells and gave 30 names that passed twice. All cells would take almost 1,000 rounds of that size.
- It would probably also stop early: 73 of the 108 testable cells had no description that held. Those 108 were picked because they help in everyday sentences, so they say little about the other cells.
- So there are at least two routes: name single cells with less work each, and find combinations for what single cells do not tell.

**When do we say "we cannot"?**
- Every step gets its own pass/fail rule before it runs, as always. We write down the score after each step, also when it does not move.
- If the score stops rising, we can say "not with these methods, on this AI". That does NOT show that nobody can.
- A cell without a name is a result as well: perhaps it has no meaning by itself. "We could not name it" and "there is nothing to name" are different claims, and the second needs its own test.

**First steps (59, 60, 61; 26 Dec 2026).** Three questions, each with its own researcher (a Claude helper), rules fixed and reviewed before running:
- **How many single cells can be named at all?** Of 96 drawn at random, 28 hold: about 29% (margin 18% to 39%). **Corrected by 62:** a second round of 96 gave about 45%, both together about 37%. Rounds differ more than the margin suggested, so read it as "somewhere between a quarter and a half". One by one, with this method, we would probably stop there. That is an estimate of the ceiling, not a proof of one.
- **Do named cells make a chain?** Not as a whole. Furniture cell -> furniture words is true; "after sitting" -> furniture cell just missed the bar; "sat" -> furniture cell does practically nothing.
- **Do three cells that are on together say more than one?** Not shown. This is one simple form of combination, not the idea as a whole.
- The score stays at 67. The 28 new cells passed one test, and a cell goes on the page after two.

**Next steps (62, 63; 26 Dec 2026)**
- **The middle is harder to read, but not unreadable** (62). The hint of 59 was too strong. Weak cells are harder to describe, and the middle has more of them.
- **Mixtures of all 896 numbers are clearly easier to read than single cells** (63): 23 of 32 hold, against 9 of 32 cells and 12 of 32 fakes. This is the human's founding idea, and the best result for it so far on ordinary text. Many of them say something simple, such as which word is there, and we do not know yet whether the AI uses them.
- A third score is needed: how much of the 896 numbers our readable mixtures cover. Not measured yet. The 128 of the search see 50% of the differences, but only 52 were found twice, and we tested 32.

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

**Second experiment: is what is left the meaning? (done)**

Removing the language = subtracting each language's own average, taken from the first 20 pairs. (Comparing texts this way already exists.)

*Matching (`04_find_meaning.py`), 20 new pairs*
- Question: among 39 other new sentences, German and English mixed, is the nearest one the translation? Guessing gets 3%.
- With the language removed: 98% at stage 5 (chosen on the first pairs), 100% at stages 6-20.
- With the language left in: 0-50%.
- Letters alone: 5-20%. An untrained model of the same shape: 0-3%. So it is not just spelling.
- The "random" column adds a random gap between the languages instead of removing one, so it is a weak comparison. The untrained model and the letters are the ones that count.

*Trick sentences: who does what to whom, 16 items, guessing = 8*
- "Der Hund beißt den Mann" matched the right English sentence 16 of 16 (last token, stages 9-11).
- "Den Mann beißt der Hund" means the same but names the man first: 1 of 16. So the pattern we read follows WHO IS NAMED FIRST, not who does it.
- Yet the model knows. Asked who does it, it got 15 of 16 in English, 15 in normal German and 16 in flipped German.
- So the roles are in there somewhere, and our way of reading misses them.

*Pushing a topic across languages (`05_push_meaning.py`), 10 new German openings*

Topic recipes made ONLY from English sentences (8 per topic), pushed while the model writes German. Setting chosen on 4 other openings: stage 6, strength 4.

| Pushed | Texts about that topic | About one of the other topics |
|---|---|---|
| War | 5 of 10 | 0 |
| Food | 8 of 10 | 0 |
| Music | 8 of 10 | 0 |
| Sea | 5 of 10 | 0 |

- Without a push, each topic turned up in 0-1 of 10 texts. With random pushes of the same size, in 0-2% of 80 texts.
- 38 of 40 pushed texts were judged to be still German.

*What we can say:* in this model, topics are held in a form that English and German share, and we can read it and push it. We have NOT found full meaning: who does what to whom is missing from what we read.

*Limits*
- One model, two related languages, short simple sentences, four broad topics.
- The pushed German is poor and loops a lot. Some texts slid into digits or exercise questions.
- Topics are judged by a word list written before the run. It can miss texts: "Fluss" does not count as sea.
- The results for trick sentences jump around between stages. The 16 and 1 out of 16 hold at three stages in a row.

**Third experiment: hide the answers (done)**

The theory, in the human's words: the numbers and calculations should be interpretable if a pattern is found, like a system of equations. The testable version: what the model holds is a sum of ingredients, and they can be found WITHOUT being told what to look for. (This idea already exists.)

*Finding them (`06_hidden_answers.py`)*
- 104 mixed sentences: German and English, about war, food, music, sea or nothing in particular. No labels used.
- We solve for ingredients and amounts together. Amounts cannot be negative, and each sentence should need only a few ingredients. Settings fixed before the first run: stage 6, 8 ingredients.
- Then we open the answer key and test on 104 new sentences. Guessing = 50%. Average over 10 random starts:

| | German | English | War | Food | Music | Sea |
|---|---|---|---|---|---|---|
| Our ingredients | 100% | 80% | 94% | 97% | 87% | 86% |
| From scrambled numbers | 77% | 77% | 64% | 61% | 56% | 58% |
| Untrained model | 67% | 74% | 48% | 53% | 48% | 47% |
| Shared letters, no AI | 80% | 93% | 53% | 54% | 52% | 57% |

- It found German and all four topics. It did not find "English": plain letters do better there.
- 8 or 16 ingredients work about equally well for topics (91-96% at low sparsity). With 4, topics drop to 69-78%.
- The ingredients rebuild only 29% of the numbers of new sentences. The other 71% is unexplained.

*Adding and subtracting them (`07_add_ingredients.py`), 10 openings per test*

| Pushed | Opening | Result |
|---|---|---|
| German | English | 9 of 10 turned German (random: 0 of 80) |
| Topic as found | German | On topic, but always in ENGLISH |
| Topic minus its language part | German | On topic in German: war 9, food 10, music 10, sea 4 of 10 |
| Topic + German | English | On topic in German: war 5, food 8, music 4, sea 3 of 10 |

- Surprise: the topics came out as "topic + English" stuck together. Subtracting the language gave the topic alone, and adding German gave a German topic text from an English opening.
- Random pushes of the same size: each topic in 0-4% of 80 texts.
- The last two rows were thought of after seeing the topics come out in English. Nothing was tuned for them, and they were run once.

*What we can say:* for language and these four topics, in this model at stage 6, the theory holds. The ingredients can be found without labels, and they add and subtract.

*Limits*
- We chose the sentences, so language and topic were the biggest differences there. The maths finds what varies most. On ordinary mixed text it may find other things, or nothing clear.
- This is about what the model STORES at one stage, not how it CALCULATES from one stage to the next.
- Who does what to whom is still missing.
- The pushed text is poor and loops, and strong pushes invent words.
- The English word list was written after seeing some output. It also counts the German word "war" (was) as English war, so the English war column is too high.

**Fourth experiment: ordinary text (failed, and worth it)**

Same maths, on text nobody here chose: 3,000 Wikipedia sentences (WikiText-2) to solve, 3,000 from other articles to test. Stage 6, 64 ingredients, fixed beforehand.

*The blind quiz (`08_ordinary_text.py`, names in `08_names.md`)*
- Claude named 18 ingredients from examples, without knowing that 6 chosen at random were fake (solved from scrambled numbers). Then Claude used only the names to pick which 3 of 6 new sentences contained each one.
- Real ingredients: 32 of 36 right (89%). Fake ones: 15 of 18 right (83%). Guessing: 50%.
- So being able to name an ingredient proves nothing. Fake ones can be named almost as well. Without the fakes this would have looked like a success.
- Claude suspected 7 fakes while naming; 4 of them were fake, and it missed 2.
- We did not push these ingredients, because there was no claim left to test.

*Why it failed (`09_why_it_failed.py`)*
- A few tokens hold enormous numbers: 6 of 42,390 are over 10 times the typical size (the largest 1516, typical 13). All 6 were the first token of a sentence, such as "Only" and "Along". They drown the sentence average.
- The solution was not repeatable. A second random start found 2% of the same ingredients (in 08).
- When every token counts equally, 1,500 sentences:

| Ingredients | Found again, real | Found again, scrambled |
|---|---|---|
| 16 | 81% | 19% |
| 64 | 5% | 0% |

- So with that fix and fewer ingredients, the maths does settle on something repeatable. We have NOT checked yet whether those 16 mean anything.
- Our own 208 sentences have no such giant tokens (largest 18), so experiments 02 to 07 are not affected.

*Lessons*
- Always look at the sizes of the numbers before averaging.
- Always put fakes in a naming test.
- Check that a second start finds the same thing before giving anything a name.

**Fifth experiment: the quiz again, with the fix (passed)**

`10_quiz_again.py`, names in `10_names.md`. Every token counts equally, 16 ingredients, 10 real and 10 fake in the quiz, freshly drawn sentences. The bar was set beforehand: real must beat fake by a gap that luck gives less than 5% of the time.

| | Right picks | Rebuilt (new text) | Found again |
|---|---|---|---|
| Real | 30 of 30 (100%) | 30% | 75% |
| Fake (from scrambled numbers) | 24 of 30 (80%) | 7% | 50% |
| Guessing | 50% | | |

- Luck gives a gap this big 1.6% of the time. Passed.
- The 10 real ones, as named before the quiz: measurements with units, naval and military operations, lists of people's names, chemistry, hedging and commentary, public services and social policy, Hindu and Indian religion, story scenes, sports scores, release and opening dates.
- While naming, Claude guessed which 10 were fake and got 9 right. Last time that did not work (4 of 7). The real ones now look different from the fakes to a reader.

*What we can say:* on Wikipedia text, at stage 6, the maths finds ingredients without labels that a reader can name, and the names predict new sentences better than names for fakes do.

*Limits*
- The gap is real but not huge: fakes still score 80%. A random mix of numbers also picks out similar sentences.
- Claude named, answered and guessed the fakes, so it was not fully blind. A human taking the quiz would be a better test.
- This was the second attempt. The fix was chosen because it made the solution repeatable, not by looking at quiz scores.
- Fakes were "found again" 50% of the time here, more than the 19% in 09, so repeatability alone is weak evidence.
- NOT tested: whether the AI uses these ingredients (pushing), and whether plain word counting without any AI would find the same ones.

**Sixth experiment: where is the answer decided? (`11_where_is_it_decided.py`)**

New direction from the human: do not judge the AI by what it should answer. Ask why it answers what it does, and accept that there may be no accurate "why".

*Is the answer the same every time?* Two separate starts of the model gave exactly the same numbers and the same text. With the dice roll on, the text differed. All experiments here run with it off, or read the chances directly.

*The swap:* two sentences that differ in one word (France / Germany). While the model reads one, we replace what it holds at one place and stage with what it held for the other, and see whether its answer moves to the other sentence's answer. 5 sentence types, 40 pairs each. Right or wrong answers do not matter.

How often the other answer took over completely:

| Stage | Swap at the word that differs | Same place, random | Same place, third sentence | Swap at the last word | Same place, random | Same place, third sentence |
|---|---|---|---|---|---|---|
| 0 | 100% | 9% | 0% | 0% | 0% | 0% |
| 8 | 79% | 6% | 3% | 5% | 1% | 1% |
| 14 | 65% | 8% | 3% | 12% | 3% | 4% |
| 18 | 34% | 3% | 6% | 39% | 6% | 9% |
| 20 | 22% | 3% | 4% | 56% | 8% | 5% |
| 22 | 1% | 1% | 1% | 94% | 8% | 0% |

*What is NOT a finding:* 100% at stage 0 and about 100% at the end are guaranteed by the design. The differing word is the only difference at the start, and the next word is always read from the last word.

*What we can say*
- When the handover happens. What matters sits at the differing word for a long time and moves to the last word late, mostly between stages 14 and 22 of 24.
- It differs per sentence type. Typical stage where the last word takes over: feeling 15, place 16, opposite 19, kind 20, capital 22.
- For capitals, opposites and kinds, almost nothing passes through the words in between (at most 4%). For feelings and places, a part does (41% and 27%).
- Both halves of the pairs gave a similar map, with differences of up to about 20 points.

*What it does NOT show*
- It shows WHERE and WHEN, not WHY. We do not know what is moved, or how the model gets from "France" to "Paris".
- "Facts go straight, open sentences go through the other words" is only a hunch: 5 sentence types, one wording each, and the sentences also differ in length.

*Flaws*
- The "shift" score is too generous: numbers from a third sentence score up to 47%, just for moving away from the first answer. The table above uses the strict measure instead.
- For many opposites and feelings the model's top answer is a blank line ("____"), as in a school exercise. Those pairs compare a blank with a word.

**Seventh experiment: what is handed over? (`12_what_is_handed_over.py`)**

Question: at the word "France", has the model already worked out "Paris", or does it only hold "France"?

The test: take what it holds at "Germany" in a LANGUAGE question and put it into a CAPITAL question about France. "Berlin" means only the country was handed over. "German" means the finished answer was. The rule was fixed before the first run: only stages where a normal swap works at least half the time, and one outcome must be twice as common as the other.

| Group | Cases | Country (Berlin) | Finished answer (German) | Rule says |
|---|---|---|---|---|
| Countries | 80 | 83-99% | 0% | only the country |
| Countries, asked as question and answer (bad question, see the correction before 17) | 80 | 76-89% | 1-7% | does not count |
| Animals (baby, home, group) | 80 | 57-76% | 3-5% | only the animal |

(Ranges are over early, middle and late stages. The first run had 24 cases of the first group; the rest was added to see if it held.)

*What we can say:* before the handover, the key word tells the last word WHICH country or animal it is, not the finished answer to the question. The step from country to answer happens at the last word.

*What it does NOT show*
- HOW the last word gets from "Germany" and "capital" to "Berlin". The why is still open; we only know better where to look.
- That "Paris" is absent at "France". The word may hold many facts about the country at once, whatever the question was. We only show that no question-specific finished answer is passed on.
- The second look (reading the numbers directly as words) found no answer at the country word in the middle stages: close to guessing for countries, slightly above for animals. That is one simple way of reading, so it is only a hint.

*Weak spots*
- Animals are less clear: 40% of the outcomes there were neither answer. So the question does leave some trace on the word.
- Mostly capitals and languages in the first group. The model answered "the" or a blank to the other questions.
- In the question-and-answer group the model often just repeats the country ("continent of Germany": Germany). Those cases say little.
- A first new wording gave 0 usable cases and was replaced.

**Tests for our tools (`tests/`)**
- 21 tests: same input gives identical numbers, also across separate starts; swapping in the same numbers changes nothing; the solver finds ingredients we planted and does not find them in scrambled numbers.
- Checked by breaking the tools on purpose: each time the right tests failed.

**Eighth experiment: inside the last step (`13_open_the_last_step.py`, `14_what_the_parts_do.py`)**

Each layer has 14 "lookers" (attention heads: fetch from earlier words) and 1 "thinker" (the MLP: works on what a word holds). We swapped single parts at the last word between two capital questions. (Swapping single parts already exists as an idea.)

*Which parts? (13)* Chosen on 15 countries, judged on 15 others, 40 pairs. Rule fixed beforehand.

| Parts swapped | Brings the other answer | Taking them away removes it | Random sets of the same size |
|---|---|---|---|
| 1 (looker 21.6) | 5% | 33% | 0% / 0% |
| 3 (+ thinker 21, looker 21.1) | 53% | 100% | 0% / 0% |
| 5 | 90% | 100% | 0% / 12% |
| All 180 scanned | 100% | - | - |

- No single part explains it. A group of 3 passes, but only just (53%, the bar was 50%).
- The two lookers give 92% and 82% of their attention to the country word.
- The same 3 parts also work for "language" (75%), less for another wording of capital (38%) and for baby animals (38%).

*What do the lookers bring? (13, repeated more fairly in 14)*
- Verdict by the rule: raw material, not the ready answer.
- The first test of this was unfair: everything else was frozen at the first country's values and kept voting for its capital. With everything else at the average over all countries, the lookers alone still give the answer in only 0% (capital) and 4% (language).
- All three parts together give 27% and 33% in that setting. So they make the DIFFERENCE between two countries, but are not enough by themselves.

*Who knows the question? (14, 25 countries)* Same country, parts taken from the language question and put into the capital question:

| Swapped in | Still the capital | Flips to the language |
|---|---|---|
| The two lookers | 96% | 0% |
| All three parts | 76% | 0% |
| Thinkers 21, 22 and 23 | 24% | 0% |
| The last word itself, stage 21 | 0% | 96% |
| The last word itself, stage 16 | 0% | 84% |
| The country word, stage 16 | 92% | 0% |

*The picture so far, for this kind of question:*
1. The last word already holds WHAT is asked, by stage 16.
2. Around stage 21, a few lookers fetch WHICH country.
3. The last thinkers are needed to turn the two into an answer: swapping them breaks it, without giving the other answer.

*What it does NOT show*
- How step 3 works. That is the actual "why France gives Paris", and it is still open.
- That these 3 parts are special to capitals. They also work for languages.
- Anything about other kinds of questions, or other models.

*A warning for ourselves:* reading the lookers directly as words showed "Paris" for 90% of the countries, which looked like a ready answer. It was misleading. The same reading favoured the capital equally often whether we asked for the capital or the language (32% both times).

**Experiments 15 and 16: change a stored fact**

*Question:* can we change "France -> Paris" in the weights, and predict what else changes?

*How:* the last step of a thinker is switches x weights = what it adds. We record the switches and solve for the smallest change of the weights: France must add what another country adds, 14 other countries must stay the same. There are 4864 unknowns for 15 equations, so a solution nearly always exists and proves nothing. Only sentences outside the equations count. (That facts can be changed by editing weights is an existing idea. We did not look up how.)

*Prediction from 11 to 14, fixed beforehand:* changed at the last word, the capital changes and the language stays. Changed at the country word, both change. "Changes" = at least 50%, "stays" = at least 80%.

*At the country word, thinkers 0 to 3 (15), 20 pairs:* the other country's answer in 100% of all capital questions and 95-100% of the language questions. Other countries kept their capital in 99%. A random change of the same size: 0%. The prediction held, but:
- *It is a new name, not a new fact (16).* Asked to repeat the word "France", the changed model says the other country in 100% (12 and 19 pairs). It reads the word as another word.
- Asked backwards ("Paris is the capital city of"), 14 of 17 still name their own country.
- So this teaches us little about where the fact is. The equations did do exactly what they were solved for, and it carried over to new sentences.

*At the last word: the prediction failed.*
- Thinkers 21 to 23 adding what they add for the other country (15): 0% the other capital, even in the taught sentence. Often neither answer. The lookers still bring the old country.
- Fairer test, one thinker adds the whole difference (16, designed after seeing 15). The taught sentence then works by construction:

| Changed | Taught sentence | New words 1 (3 pairs) | New words 2 (20) | New words 3, question and answer (10) | Language stays (15) | Language stays, new words (19) |
|---|---|---|---|---|---|---|
| Thinker 18 | 0% | 0% | 0% | 0% | 93% | 89% |
| Thinker 20 | 10% | 0% | 0% | 0% | 87% | 84% |
| Thinker 21 | 100% | 67% | 95% | 0% | 7% | 16% |
| Thinker 22 | 95% | 0% | 100% | 0% | 27% | 47% |

- Thinkers 21 and 22 carry over to one new wording, but not to the question-and-answer form, and the language answers break. So it is not a clean change of one fact.
- Thinkers 18 and 20 did not even give the taught answer reliably: the later layers partly undo the change.

*What it does NOT show*
- That the fact is not in these thinkers. The equations never said that the language must stay the same. With such equations it might.
- That the fact is in one place. It may be spread over several.

**Correction to 12, 15 and 16: a bad question**

To "Question: What is the capital of Germany? Answer:" the untouched model answers "Germany". For 19 of 32 countries it names the country, for 9 it says "The", and only 4 answers are a capital. We had not looked.
- In 15 and 16 the column "new words 3, question and answer" says almost nothing about capitals. "It does not carry over to the question-and-answer form" is withdrawn.
- "Which language do people speak in ...? Answer:" has the same problem for about half of the countries.
- In 12 the row "asked as question and answer" used the same kind of wording. "Only the country is handed over" is hardly a surprise when the answer IS the country. That row no longer counts as support. The main run of 12 and the animals used other wordings.
- Lesson: print the untouched answers and read them before using a question.

**Experiments 17 and 18: equations that also say what must stay**

*Question:* 16 changed the capital but broke the language. The equations never said that the language must stay. Does a clean change of one fact exist if they do?

*How:* one thinker at the last word, solved as in 16. Extra equations: more wordings for the capital (must change), and other topics of the same country (must stay). 14 other countries must stay in all of them. In every round one capital wording and one WHOLE topic are left out, and only those are judged. Bars fixed beforehand: capital at least 50% the other country's, left-out topic at least 80% own, left-out countries at least 90% own.

*17, 48 pairs:*

| | Capital changes | Left-out topic stays | Left-out countries stay |
|---|---|---|---|
| Thinker 21, as in 16 | 83% | 26% | 96% |
| + more wordings | 90% | 22% | 94% |
| + other topics | 83% | 77% | 96% |
| + both | 96% | 72% | 93% |
| Thinker 22, as in 16 | 77% | 49% | 97% |
| + more wordings | 90% | 32% | 94% |
| **+ other topics** | **75%** | **85%** | **97%** |
| + both | 88% | 74% | 95% |
| Random, same size | 0% | 94-97% | 96-99% |

- The "must stay" equations help topics they have never seen. More capital wordings make the change stronger, but less precise.
- One of 8 settings passed, not by much, and currency stayed in only 59%. So we repeated that one setting.

*18, the same setting, 60 new pairs, new wordings and topics:* it holds.

| | The other country's | Own | Cases |
|---|---|---|---|
| Capital, new wordings | 73% | 0% | 161 |
| New topics (neighbour, sport, sea, climate, rule, internet, phone) | 1% | 91% | 280 |
| Left-out countries, capital | | 94% | |
| Other cities (port city, city in the south) | 53% | 0% | 36 |

- **The change is not about the capital only.** Asked for another city in France, the model never gives its old answer, and in about half of the cases it names the other country's capital. A random change leaves these answers alone (97%).
- So what we can change cleanly from other topics is closer to "the city that goes with France".
- A first run of 18 could not judge the topics (6 cases): the model gave no real answer to most of those questions. We chose new ones on the untouched model only. The capital wordings were the same in both runs.

*What it does NOT show*
- That "capital" and "city" cannot be separated. The equations never said that other cities must stay.
- That this is where the model stores the fact. We found a place where it CAN be changed.
- That the change is complete. We only look at the first word of the answer. In about a quarter of the cases the new answer is neither capital.

**Experiments 19 and 20: can capital and other cities be separated?**

*Question:* in 18 the other cities of the country changed along with the capital. Was the change too rough, or does the model keep them together?

*How:* the setting of 18, plus six city sentences that must stay ("A well-known port in France is the city of"). Judged on city sentences that are not in the equations, and only where the untouched model names a real city other than the capital. We read the untouched answers first.

*19, 60 pairs, bars fixed beforehand:*

| | Without city equations | With city equations | Random change | Bar |
|---|---|---|---|---|
| Capital: the other country's | 73% | 55% | 0% | 50% |
| Other cities: own | 5% | 93% | 93% | 80% |
| Topics: own | 92% | 92% | 95% | 80% |
| Left-out countries: own capital | 93% | 96% | 99% | 90% |

- It passes, but the capital only just, and it differs a lot between sentences (28% to 78%).
- Capital questions without the word "capital" ("The parliament of France is in the city of") changed in 87% without and 40% with the city equations. So the change is not tied to the word "capital".

*Doubt:* the sentences that stopped changing ended in "the city of", like most city sentences in the equations. Did the equations only learn to leave that ending alone?

*20, 45 new pairs, designed after seeing 19, rule fixed before running.* Capital and city sentences that end the same way:

| Capital sentences in the equations | Capital changes, same ending | Other cities stay, same ending | Capital changes, other ending | Other cities stay, other ending |
|---|---|---|---|---|
| Other ending | 31% | 92% | 55% | 78% |
| Same ending | 71% | 89% | 74% | 83% |
| **Both (decides)** | **72%** | **87%** | **81%** | **76%** |

- By the rule: separated by meaning, not only by the ending. But the ending does matter: without an example of it in the equations, the change carries over badly.
- So the change in 18 was too rough. The model gives us enough to tell "capital of France" from "other city in France" here.

*What it does NOT show*
- How the model uses this difference by itself, or that the fact is stored here.
- Anything beyond capitals and countries. 15 to 20 are all about ONE kind of fact, with sentences we wrote ourselves. More tests of this kind will not tell us how the model gets its answers in general. The next step should be broad.

**Experiments 21 and 22: ordinary sentences**

*Question:* 11 to 20 were about a few kinds of questions we wrote ourselves. Do "few words decide" and "handed over late" hold for how the model works in general?

*How (21):* 480 sentences from 463 Wikipedia articles, cut after 24 pieces. The model's own next piece is the answer, if its chance is at least 20% (75% of the sentences tried).
- *Which words:* blank out one piece at stage 0. It decides if at least half of the chance is lost. The last piece is not counted.
- *When:* at each stage, blank out everything but the last piece. The first stage from which half of the chance is kept is the handover.
- A blank is the average of what the model holds. As a check: another sentence's numbers. The two agree within 3 stages for 76% of the sentences.

*Results of 21, by the rules fixed beforehand*

| Deciding pieces | none | 1 | 2-3 | 4-6 | 7 or more |
|---|---|---|---|---|---|
| Answers | 28% | 31% | 28% | 10% | 3% |

| Handover at stage | 0 | 1-7 | 8-13 | 14-19 | 20-23 | Median |
|---|---|---|---|---|---|---|
| Ordinary sentences | 0% | 8% | 35% | 48% | 8% | 14 |
| The same, other sentence as blank | 5% | 11% | 23% | 51% | 10% | 15 |
| Capitals | 0% | 0% | 0% | 9% | 91% | 22 |

- *Few words decide:* yes, 87% have 3 or fewer. Half of the deciding pieces are within 3 pieces of the end.
- *Handed over late (stage 14 or later in 75%):* in between, 56%. Capitals are not typical. What we learned about timing from them does not hold in general.
- *Kinds of answers work differently (4 stages, both halves):* not shown. Medians per kind lie between 12 and 18, except repeats (19 to 21), which had only 13 cases, too few to count.

*22: two patterns from 21, on new sentences, rules fixed before running*

| | Handover, average as blank | Handover, other sentence as blank |
|---|---|---|
| Repeats (60) against content words the model was equally sure of (60) | 19 / 16, holds | 20 / 17, holds |
| 4 or more deciding pieces (24) against none (13) | 20 / 15, holds | 21 / 17, does not hold (shuffled 6.9%, bar 5%) |

- *Repeats:* saying a word that was already in the text is handed over about 3 stages later. This is exactly at the bar we set. With equally few deciding pieces (1 to 3) the difference is 2 to 2.5 stages.
- *More deciding words, later:* weak. It misses the bar with the second blank, there are few cases, and it is partly built in: an answer that survives losing any single word is sturdier anyway.

*What it does NOT show*
- Why repeats come later, or which parts do it.
- What happens in the 28% where no single earlier word decides. The last piece alone is not enough there either (median stage 11), so the information seems to be spread over several words.
- Anything about answers the model is unsure of (below 20%), or about texts longer than 24 pieces.
- "Kinds" are simple rules for sorting words. Better groups may exist.

**Experiments 23 to 26: let the numbers form groups**

*Question:* our own kinds of answers mostly did not differ in timing (21). Do answers fall into groups by HOW they are made, if only the numbers decide?

*How:* 3000 new Wikipedia sentences, three sets of 1000 with different articles. A fingerprint for every answer: for each of the 360 parts (336 lookers, 24 thinkers), the share of the chance that is lost when that part does its average thing at the last word. Similar fingerprints form a group.

*23, a shortcut that failed:* estimating all removals from how sensitive the answer is to each part. Correlation with really removing them 0.26, we needed 0.7. (Lookers 0.78, thinkers 0.26.) Not used. Instead we really remove every part, but calculate only the last word again. A test shows this gives the same numbers, about 47 times faster.

*24, groups, rules fixed before 23:*

| Groups | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Found again by two separate sets (bar 0.7) | 0.96 | 0.92 | 0.57 | 0.74 | 0.78 | 0.67 | 0.53 | 0.55 | 0.55 |

- They fit better than 20 fake clouds with the same averages and correlations, and (25) than 20 tougher fakes that also copy the values of every single part.
- They go together with our kinds, which they never saw (0.34 bits, shuffled at most 0.05). But they are not the same sorting (agreement 0.09).

*25, doubts:* nearly every group was about thinkers 0 and 23. Without those two, only 2 or 3 groups are found again (0.88 and 0.70), and they are different groups (agreement with the old ones 0.13 and 0.14). So the groups pass the rules, but which groups we get depends on two loud parts. We do not read more into them.

*What came out of it (explained differently in 27 and 28: it is mostly about rare words):* one group had many names, words and parts of words, and relied on thinkers 19 to 23. Prediction, tested on the two sets we had not looked at in this way: content relies more on thinkers 19 to 22 than grammar words and signs. Pairs that the model was equally sure of, bar 10 points:

| Average share of the chance lost | Content | Grammar and signs | Difference |
|---|---|---|---|
| Set 1, 293 pairs | 29% | 1% | 28 points |
| Set 2, 283 pairs | 31% | 2% | 29 points |

*26, a doubt about that:* "removed" meant "gets its average", and most answers are grammar words and signs. Did the average favour them? With the same 576 pairs:

| The thinker is replaced by | Content | Grammar and signs | Difference |
|---|---|---|---|
| Average of grammar and signs | 32% | 2% | 30 points |
| Fair average, half and half | 30% | 2% | 28 points |
| Average of content | 28% | 2% | 27 points |
| Nothing (zero) | 31% | 6% | 25 points |

It holds. Shuffled pairs never gave such a difference (25).

*Fits with before:* for capitals, thinkers 21 to 23 were needed to turn "France" and "capital" into an answer (14), and thinker 22 was where we could change it (17, 18). Now the same region matters for content in ordinary text.

*What it does NOT show*
- WHAT these thinkers do. "Looks up knowledge" would fit, but we have not tested that.
- That it is about meaning. Content words are also rarer than grammar words. Being rare could be the real reason.
- That grammar is made without thinkers. No single one of these four is needed. Together they might be.

**Experiments 27 and 28: content, or just rare?**

*Question:* 25 and 26 found that content relies on thinkers 19 to 22 and grammar words hardly do. Content words are also rarer. Which of the two is it?

*How:* count every piece in all our Wikipedia sentences (1.3 million pieces). Compare answers the model was about equally sure of: other kind but equally common (within a factor 1.5), and same kind but at least 10 times as common. A difference counts from 10 points.

*27, the 3000 answers of 24:*

| Share of the chance lost | | | Difference | Pairs |
|---|---|---|---|---|
| Equally common: content / grammar and signs | 20% | 12% | 8 points | 124 |
| Equally common: whole content words / grammar words | 16% | 15% | 1 point | 60 |
| Content: rare / common | 36% | 24% | 12 points | 347 |

By the rule: rarity. But the cleanest comparison had only 60 pairs, so we repeated it.

*28, 1510 answers from new sentences, whole words only:*

| Times in our text | 3-30 | 30-300 | 300-1,000 | 1,000-3,000 | 3,000-10,000 | over 10,000 |
|---|---|---|---|---|---|---|
| Content | 32% | 23% | 19% | 12% | - | - |
| Grammar words | 15% | 16% | 6% | 4% | 4% | -4% |

| | | | Difference (95% margin) | Pairs |
|---|---|---|---|---|
| Equally common: content / grammar words | 17% | 10% | 7 points (4 to 10) | 356 |
| Content: rare / common | 28% | 14% | 14 points (10 to 18) | 276 |
| Grammar words: rare / common | 13% | 0% | 13 points (11 to 15) | 342 |

- Rarity matters, within both kinds. "Content relies on these thinkers" was mostly "rare words rely on these thinkers".
- By the rule, being content plays no LARGE part. It passes only just, and the 7 points that are left are not luck (shuffled 0.0%). So: a small part, or a sign that our way of sorting and counting is rough.
- For the most common words, removing one of these thinkers even helps a little (-4%).

*What it does NOT show*
- Why. A guess that fits (tested in 29 and 30, it failed): late in the calculation the model leans towards common words, and these thinkers push towards the special word that fits here. Not tested.
- "Rare" is counted in Wikipedia, not in what the model was trained on. We cannot see that.
- Rare words also differ in other ways, such as length and how surprising they are. We only held certainty equal.

**Experiments 29 to 31: does the AI fall back to common words?**

*The guess from 28:* late in the calculation the model leans towards common words, and thinkers 19 to 22 push towards the special word. *Prediction:* without them it falls back to common words.

*The trap:* disturb a rare answer in any way and the new one is probably more common. So we compared with four other groups of four thinkers, at equal damage (old answer equally common, equal share of the chance lost). 2000 new sentences, any answer. Rules fixed before running: (1) when the answer changes, the new one is more common in at least 2/3 of the cases, (2) and at least twice as common as after equal damage elsewhere.

*29, switched off = the thinkers give their average:*

| Switched off | Answer changed | New one more common |
|---|---|---|
| 3-6 | 26% | 58% |
| 7-10 | 22% | 54% |
| 11-14 | 23% | 58% |
| 15-18 | 43% | 74% |
| 19-22 | 53% | 85% |

3.7 times as common as after equal damage (margin 2.9 to 4.7). Both rules passed. But with nothing instead of the average it was only 63%, so we did not trust it.

*30, is it the average we put in?* "Leaning" = how common the next word is on average, over all chances (log scale, 0 = unchanged). For the first claim the fair average AND nothing had to pass.

| 19-22 give | New one more common | Against equal damage | Leaning | Both rules |
|---|---|---|---|---|
| Average of sentences with a common answer | 90% | 5.3 times | +0.57 | pass |
| Fair average (half common, half rare) | 83% | 3.4 times | +0.40 | pass |
| Average of sentences with a rare answer | 77% | 1.6 times | +0.24 | fail |
| Nothing | 63% | 1.6 times | -0.14 | fail |

- "Without these thinkers the model leans to common words": does NOT hold. With nothing, the whole leaning even goes slightly to rarer words.
- "The average push of these thinkers is towards common words": holds. From nothing to the fair average the leaning moves +0.55, for the other groups at most +0.20 (15-18). This rule was written after seeing the hint in 29, on the same sentences, so it needs new sentences before we lean on it.

*31, does 28 survive this?* 28 also used the average. Again with 819 pairs, rare against at least 10 times as common, equally sure:

| Replaced by | Rare loses | Common loses | Difference |
|---|---|---|---|
| Average, common answers | 27% | -2% | 28 points |
| Fair average | 25% | -1% | 26 points |
| Average, rare answers | 24% | 0% | 24 points |
| Nothing | 29% | 6% | 23 points |

It holds in every version. Rare words do rely more on these thinkers. Only our explanation was wrong.

*The new picture (a guess, not tested):* these thinkers do two things. A part that is the same for every sentence pushes towards common words, like a habit. A part that differs per sentence can go against it and lift a rare word. Take away only the second part and the habit wins.

*What it does NOT show*
- That the two parts are really separate inside the model. We split them by calculation.
- How the push works. Read straight as words, the average hardly goes with how common a word is (+0.05 and +0.11), so it must work through later steps or in a way we do not read well.
- "Nothing" is a state the model never meets. It breaks more answers (65%), so that row also contains plain damage.

*Lesson:* "switched off" is not one thing. What we put in its place can create the result. From now on: always at least a fair average and nothing.

**Experiment 32: a habit and something special?**

*The picture from 30:* thinkers 19 to 22 do two things. *How we tested it:* split what they give at the last word into the habit (their fair average) and the special piece (this sentence minus the habit), and put in only one. 2000 new sentences. "Kept" = how much of the answer's chance is left. Bar: 10 points.

| 19-22 give only | Leaning to common words | Rare answer keeps | Common answer keeps |
|---|---|---|---|
| Habit | +0.36 | 17% | 98% |
| Special | -0.26 | 58% | 80% |
| Nothing | -0.22 | 8% | 73% |
| Special of another sentence | -0.30 | 3% | 42% |

| Prediction | Result | Strict habit | Equally sure |
|---|---|---|---|
| 1. The habit pulls to common words (>= 0.2, twice the groups 11-14 and 15-18) | +0.58, others +0.04 and +0.19: true | +0.41, others +0.02 and +0.09: true | - |
| 2. Rare: special keeps more than habit | +42 points: true | +40: true | +44: true |
| 3. Common: habit keeps more than special | +17 points: true | **+8: NOT true** | +19: true |
| 4. Rare: own special keeps more than another's | +55 points: true | +58: true | - |

*Strict habit* (added after seeing the first result, same sentences): the habit was half built from common answers, which may be why it helps them. Built from rare answers only, prediction 3 has the right direction (margin +5 to +11, shuffled 0.0%) but misses the bar. So part of it came from how we built the habit.

*What we can say*
- The habit is real and pulls towards common words, far more than in the two groups before it. It showed on new sentences and with the strict habit.
- A rare word needs the special piece, and it must be the one of its own sentence.
- That the habit alone is enough for common words: probably, but only clearly with a habit that has seen common answers.

*What it does NOT show*
- That 2 and 4 are special to these four thinkers. Group 15-18 shows 2 even more strongly (special keeps 95% of a rare answer, habit 41%). Only the change of roles, rare against common, is clearer in 19-22: with 11-14 and 15-18 the habit keeps at most 2 points more for common answers.
- What is IN the special piece.
- That these are two separate things inside the model. They do not simply add up: special alone should then give -0.58, and we measured -0.26.
- Splitting this way always gives an average and a rest. What is a finding is what each does, not that there are two.

**Experiment 33: does it hold in a second AI?**

*The second AI:* SmolLM2-360M by Hugging Face. 362 million numbers, 32 layers, 15 lookers, 960 numbers per piece. Other makers and their own mix of training text, though both have probably read some of the same web pages.

*How:* "19 to 22" means nothing in another AI. So the late group is chosen on one set of 2000 sentences and judged on another, with averages from a third (different articles). All rules were fixed before running. First the method had to find what we know in Qwen. It did: it chose exactly 19 to 22.

| | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| Late group chosen | 19-22 of 24 layers | 25-28 of 32 layers |
| A. Rare loses more than common, fair average | +23 points | +18 points |
| A. The same, nothing in its place | +20 points | +16 points |
| B. Its average moves the leaning to common words | +0.43 | +0.30 |
| B. Strongest other group of four | +0.19 | +0.13 |

Shuffled pairs 0.0% everywhere. A and B HOLD in both.

*A gap we found afterwards:* the groups of four in B leave out the last layers (23 in Qwen, 29 to 31 in SmolLM2). 30 and 32 left out 23 too. One thinker at a time, from the same measurements:

| Its average moves the leaning | Qwen | SmolLM2 |
|---|---|---|
| The very last thinker, alone | +0.54 / +0.58 | +0.33 / +0.34 |
| Strongest other late thinker, alone | +0.13 | +0.06 |

(Two values: the choosing and the judging set.) So the habit is real, but thinkers 19 to 22 are not its main source. The very last thinker is. No rule was fixed for this, so it is an observation, though it shows in both sets and both AIs.

*What we can say:* rare words rely more on late thinkers, in two AIs by different makers. The late group sits at about the same depth (79-92% and 78-91% of the way).

*What it does NOT show*
- That there is ONE special group. Every group from about two thirds of the way on shows A: it grows gradually.
- That all AIs do this. Two small ones, of a similar design.
- The special piece (32) was not tested in the second AI.

*Faster:* only the last word is calculated again when thinkers are replaced. Same group chosen, largest difference with the slow way 0.00004.

**Experiment 34: does the very last thinker carry most of the habit?**

*The claim:* the observation at the end of 33. Four rules, fixed before running, all needed in both AIs. 1500 sentences not used in 33. "Strict" = the habit is built only from rare answers.

| Rule | Qwen2.5-0.5B (thinker 23) | SmolLM2-360M (thinker 31) |
|---|---|---|
| 1. Its habit moves the leaning by >= 0.2, twice any other late thinker | +0.57, next +0.14: true | +0.33, next +0.06: true |
| 2. The same, strict | +0.68, next +0.12: true | +0.39, next +0.06: true |
| 3. At least half of the late group and all after it together | 56%: true | 32%: NOT true |
| 4. Rare: special keeps >= 10 points more than habit | -23, strict -19: NOT true | +10, strict +8: NOT true |
| 4. Common: habit keeps >= 10 points more than special | +92, strict +107: true | +66, strict +75: true |

The claim does NOT hold as a whole.

*What we can say*
- In both AIs the last thinker has by far the strongest habit of the late thinkers, and it pushes towards common words. Also with the strict habit, so we did not build that in.
- Common answers gain from the habit alone (127% to 148% of their chance) and lose with only the special piece (41% to 61%). The medians agree: the habit keeps more in 85% to 96% of the common answers.
- "Most of the habit" is too strong. In SmolLM2 it is spread over several thinkers.
- The last thinker does not work like the late group in 32. There, rare words clearly needed the special piece. Here, in Qwen, the habit does better on average and it is about even per answer (54% to 46%).

*What it does NOT show*
- Why. The special piece of the last thinker may hold common words back when they do not fit. That is a new guess.
- That the habit names common words directly. Read straight as words it goes with how common a word is, +0.23 in Qwen and +0.53 in SmolLM2. In SmolLM2 it pushes "the", "a" and the comma. In Qwen it mostly pushes digits and beginnings of names, and pushes rare nouns down.
- The late group and the last thinker overlap in "together", and pushes do not simply add up. The shares in rule 3 are rough.

**Experiment 35: the brake**

*The guess from 34:* the special piece of the last thinker holds common words back when they do not fit.

*How:* habit plus special piece is the untouched model. So we compare the untouched model with the habit alone. "Fits" is decided by the text, not by the model: did a rare or a common piece really come next? "Odds" = the chance of all 14 common pieces together (the, of, a comma, ...) against all others, on a log scale. 2000 new sentences per AI. Bar: 0.5, fixed before running.

| Rule | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. A rare piece came next: the special piece lowers the odds | 0.70: true | 0.99: true |
| 2. More than when a common piece came next, at equal odds before | 1.25: true | 1.52: true |
| 3. More than the special piece of another sentence | **0.22, shuffled 2.4%: NOT true** | 0.56: true |
| 4. Rules 1 and 2 with the strict habit | 1.15 and 1.21: true | 1.01 and 1.59: true |

It holds in SmolLM2 and not as a whole in Qwen. So the claim, which needed both, does NOT hold as it was put.

*A closer look (afterwards, no rules):* without matching, the odds drop MORE where a common piece came next (Qwen 1.71 against 0.70). That does not fit "only when they do not fit". It depends on how strong common words stand:

| Odds with the habit alone (Qwen) | Drop, rare came next | Drop, common came next | Drop by another sentence's piece (rare) |
|---|---|---|---|
| -2 to 0 | 1.22 | -0.09 | 0.62 |
| 0 to 2 | 1.71 | 1.04 | 0.90 |
| 2 to 4 | 2.64 | 1.97 | 1.11 |
| over 4 | 3.32 (10 cases) | 4.19 | 2.17 |

*The picture now*
- A part that is always on: the stronger common words stand, the more they are lowered, fitting or not. The piece of another sentence does this too.
- A part that depends on the sentence: at equal strength, words that do not fit drop by 1.7 in both AIs, words that fit by 0.5 (Qwen) and 0.2 (SmolLM2).
- Choosing when is typical for the last thinker. The other late thinkers also lower common words where a rare one comes next (up to 1.13), but hardly choose (at most 0.34).
- It mostly holds back its own habit. Against no last thinker at all, the odds are not lower: +0.69 and +0.38 where a rare piece came next, +0.03 and +0.13 where a common one did.

*Why rule 3 failed in Qwen (a hunch):* in 448 of the 1013 sentences common words stood so low already (below -4) that there was little to hold back.

*What it does NOT show*
- What the text really allowed. One next word is a rough measure: often several would have fitted.
- That there are two separate mechanisms. We only see two effects.
- Rule 2 also has a softer reading: the special piece carries information about the next word, and any such information moves the odds the right way.

**Experiments 36 to 38: where is Paris?**

*Question:* where does the AI look up that the capital of France is Paris? One-piece country names that both questions work for: 34 in Qwen, 44 in SmolLM2. "Capital" is what the untouched model itself says, right or wrong (Qwen says Istanbul for Turkey).

*36, the guess:* the fact is in the leftover: what exists only for France AND capital together. Moving the leftover of Germany into the question about France should at some point give Berlin.

*Result: failed in both.* It never gave the other capital in more than 2% (Qwen) and 0% (SmolLM2), not even at the very end. Rules 2 to 4 needed a tipping point, so they cannot be judged. I had written beforehand that about 100% at the end was guaranteed. That was wrong: it assumes that "Paris" cannot be in what France has in every question.

*37, what the failure points to:* is Paris a sum? What the last word holds for France in ANOTHER question + the usual difference between the questions, taken from the other countries only. Measured at the very end, where no later step can help. Bar 50%, fixed before running, needed in both.

| Rule | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. The sum from the language question says the capital | 53%: true | 66%: true |
| 2. Own capital is the highest of all capitals, in the language / river question (guessing 2-3%) | 65% / 71%: true | 55% / 27%: NOT true |
| 3. The sum from the river question says the capital | 0%: NOT true | 50%: true, exactly on the bar |

Only rule 1 holds in both. By our own rule the answer is "partly". A push of the same size in a random direction, or none, gives 0%.

*38, doubts (afterwards, no rules)*
- In the word list, before any calculation, France already resembles Paris more than any other capital (85% of the countries in Qwen, 73% in SmolLM2). So 2-3% is the wrong luck level for rule 2: it could simply be a copied word.
- Check: give the last word the average of the other countries in the capital question, plus the country's part. Best of 7 strengths, picked on the same countries, so generous to both.

| At the very end | Qwen | SmolLM2 |
|---|---|---|
| Copied word from the word list | 0% | 0% |
| The country's part from the river question | 76% (strength 2; at 1: 0%) | 68% (strength 1.5; at 1: 50%) |

So a copied word is not enough, and the river question really does carry something about the capital. In Qwen it is there but too weak for a plain sum.

*The picture now:* in the river question, where the answer is just "the", the last word also gets a part that points to Paris. The question seems to decide mostly whether capitals are pushed up. In Qwen the own capital becomes readable in one step of the lookers of layer 21 (language question: 9% to 88%), in SmolLM2 mainly around the lookers of layer 26. Lookers only fetch from other words, so something about Paris is probably prepared earlier, at the words before.

*What it does NOT show*
- Where the fact is stored. Read straight as words, the capital is not visible at the country word in the middle layers. Our reading may be too simple.
- That a sum explains the answer. It misses about half (Qwen) and a third (SmolLM2) of the countries.
- Anything beyond capitals and one way of asking.

**Experiments 39 and 40: trace it back**

*Question:* when does the country word have ready what is needed for "Paris", and when is it fetched? Own part = what the word holds minus the average of the other countries. "Ready": from a stage on, the own part no longer changes. "Fetched": swapping the country word no longer changes the answer.

*39: four rules, fixed before running, needed in both. All four true in both.*

| Rule | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. The bare word is not enough (at most 50% right) | 0% | 20% |
| 2. Ready at least 3 stages before swapping stops working | stage 13 and 21 | stage 1 and 26 |
| 3. The own part from the river question works too (at least 50%, and 20 points more than the bare word) | 91% | 100% |
| 4. The last word gets it straight from the country word (the other sentence's "is" instead) | 100% (0%) | 99% (0%) |

Qwen's "stage 13" is only the 80% bar: it is 94% right from stage 1, then dips to 79% in between. In both, one single layer does nearly all of it.

*40, what does that mean? (afterwards, no rules)* "Ready" could mean that Paris is there, or only that the word can be recognised as France. It is the second:
- The own part after the first layer, taken from "Yesterday my neighbour talked about France", works as well (91% / 95%). It needs only the thinker of layer 0, not the lookers. That thinker sees nothing but the word itself. So rule 1 shows that the word is put into another form, not that a fact is prepared.
- What the main lookers bring to the last word reads as the country (Qwen layer 21: 56% country, 44% language, 0% capital; SmolLM2 layer 26: 50% / 48% / 0%, layer 27: 75% / 25% / 0%). The same with the country word frozen after layer 0.
- The late thinkers at the last word are needed. If they give the average of the other countries, few capitals stay right: 24% in Qwen without 21-23, 11% in SmolLM2 without 26-31. As many thinkers just before them: 91% and 100%. No single one does it: the most important one alone costs 35 points (Qwen 23) and 11 points (SmolLM2 31).

*The picture now:* the first layer turns the word into "this is France". It waits there. Late on, the last word fetches it, still as France. There the last thinkers turn it into Paris, several of them together.

*Correction of 37 and 38:* "the river question already carries something about Paris" was too much. What is fetched there reads as the country and its language. France resembles Paris in the word list, so "own capital highest among the capitals" (37 rule 2) shows no more than that the country arrived. In 38 we did check for a copied word, but in the form it has BEFORE layer 0, and that form does not work anywhere later on. That was the wrong check.

*What it does NOT show*
- That the fact is stored in those thinkers. They are needed; other things may be needed too. Removing their own part could also break more than the fact.
- That no trace of Paris is in what is fetched. "Reads as France" means France is stronger, not that Paris is absent.
- Anything beyond capitals and one way of asking.

**Experiments 41 and 42: do the late thinkers turn France into Paris?**

*The guess from 40:* yes. Now with rules beforehand, five kinds of facts (capital, language, opposite, past tense, plural), another wording (two solved examples in front, because without them Qwen often answers "____"), and a comparison: repeating the same words, where nothing has to be turned into anything. Same late thinkers as in 40.

*Result: it does NOT hold.* Averages over the five kinds:

| Rule | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. Needed: in every kind at most 50% right without their own part (as many just before them: at least 75%) | 87% right, 80-94% per kind (96%): NOT true | 74% right, 34-97% per kind (96%): NOT true |
| 2. Repeating survives (at least 75%), by at least 30 points more | 99%, 12 points more: NOT true | 97%, 23 points more: NOT true |
| 3. Enough: right with the thinkers, at most half of that without | 100% and 86%: NOT true | 91% and 14%: true |
| 4. As 3, with what the last word holds when it only repeats | 76% and 66%: NOT true | 73% and 8%: true |

*What stays:* in SmolLM2 the late thinkers CAN do the last step, also from "France" taken from a repeat question, once nothing more can be fetched. But they are not the only way: with normal fetching, 74% survives without them. Only capitals in SmolLM2 go below 50% (34%).
In Qwen most answers are there before them in this wording.

*42, looking closer (afterwards, no rules)*
- The wording makes the difference. Capitals still right without the own part of the late thinkers:

| Wording | Qwen | SmolLM2 |
|---|---|---|
| "The capital city of X is called" (used in 40) | 32% | 12% |
| The same with two solved examples in front | 83% | 44% |

  So 40 described one wording, not how the AI finds capitals in general. With examples the AI is also surer in Qwen (35% to 88%), but in SmolLM2 hardly (83% to 89%). So sureness alone does not explain it.
- Resemblance: in the word list the own answer is the nearest of all answers of its kind in 86-100% of the words, for all five kinds, luck 2-3%. So a large part of these facts already lies in how the word list is arranged.
- But a plain sum with the word from the word list does not give the answer at the end: 0-9% at normal size (best size: up to 52%, only for languages). So resemblance alone is not shown to be the way either.
- In Qwen, "France" from the repeat question gives the answer in 67-94% without the late thinkers, except for opposites: there it says the word itself (98%).

*Correction of 40:* "the last thinkers turn it into Paris" does not hold in general.

*What it does NOT show*
- Which way the AI takes instead: thinkers before layer 21, the fetching itself, or resemblance.
- That the late thinkers do nothing. In the old wording they are needed, in both AIs.
- The late thinkers were chosen for capitals. Opposites and past tense are fetched earlier (Qwen stage 16-17), so their last step may lie earlier.

**Experiments 43 and 44: does the AI use the word map?**

*The guess from 42:* in the word list France lies closest to Paris. If the AI uses that, moving France should move the fact. The list is used at the start (word to numbers) and at the end (reading the answer out). Five kinds of facts, two wordings, rules beforehand on the averages. Moves are the smallest that do the job.

| Average over the kinds, with / without examples | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. France no nearer to Paris than to other capitals: facts lost (bar 50%) | 21% / 47%: NOT true | 22% / 35%: NOT true |
| 2. France as near to Berlin as it was to Paris: says Berlin (bar 50%) | 46% / 38%: NOT true | 46% / 44%: NOT true |
| 3. After 2 the word is still recognised (bar 75%) | 53% / 55%: NOT true | 51% / 50%: NOT true |
| 4. End, Paris's entry without its France part: facts lost (bar 50%, other direction at most half) | 81% / 96%: true | 80% / 84%: true |

By our rule the start is "partly" used. The average hides two groups, the same in both AIs and both wordings:
- *Capitals and opposites:* after rule 2's move the word is still recognised (82-100%), and the other answer comes in only 0-6%. Capitals lost when moved away: 2-10%. The nearness is NOT used at the start here.
- *Language, past tense, plural:* the other answer comes in 61-89%. But the word itself has become the other word: the repeat question then says "Germany" in 53-87%. French is so close to France that moving it moves the country. So this says nothing about using the map.

*44, doubts about rule 4 (afterwards):* to say Paris, the last word must point towards Paris's entry, so taking out any piece might break it. Fair comparison: a random direction that reaches just as far into Paris's entry.

| Lost at the end: France part / random part of the same size | Qwen, with / without examples | SmolLM2, with / without examples |
|---|---|---|
| Capital | 76 / 23%, 90 / 48% | 77 / 22%, 82 / 28% |
| Language | 94 / 63%, 100 / 89% | 97 / 74%, 92 / 76% |
| Opposite | 40 / 33%, 100 / 74% | 30 / 38%, 49 / 45% |
| Past tense | 98 / 77%, skipped | 98 / 75%, 100 / 90% |
| Plural | 97 / 91%, 92 / 87% | 97 / 94%, 96 / 94% |

So the comparison in rule 4 was too easy. Rule 4 is no general support for the map. For capitals a clear difference remains: the last word also holds France itself (nearness 0.20-0.25, where 0.06-0.09 would follow from Paris alone), and that helps Paris to win.

*The picture now for capitals:* the word goes in as France, and where it lies on the map does not matter there. At the end the last word still holds a good deal of France, and because Paris's entry contains some France, that gives Paris a push. It is a help, not the whole answer: what puts the rest of Paris there is still open.

*What it does NOT show*
- That the push from France is enough. 42 already showed that a plain sum is not.
- That the start of the map is never used. A move that leaves the word itself alone was only possible for capitals and opposites.

**Experiments 45 and 46: Paris's score, split**

*Question:* how much of Paris's score comes from "a capital", from France, and from the unknown rest? The score is a sum, so it can be split exactly. What the last word holds = the usual (average of the other countries) + own part. Own part = x * France + y * Paris + a remainder that touches neither. Two equations, two unknowns per country, solved at once because France and Paris overlap. Lead = Paris's score minus the average of the other capitals.

*Capitals, rules beforehand, needed in both AIs and both wordings (with / without examples):*

| Rule | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. France's push is 10-50% of push + Paris itself (a wrong country at most a quarter of the push) | 27% / 28%, wrong country about 0: true | 24% / 26%, wrong country about 0: true |
| 2. Without France's push at least 25% lost | 36% / 81% lost: true | 50% / 61% lost: true |
| 3. Without Paris itself at most 25% right | 0% / 0%: true | 2% / 0%: true |
| 4. "A capital" taken from the repeat question: at most 25% right | 0% / 0%: true | 9% / 5%: true |
| 5. Lookers bring at least 2/3 of France, thinkers at least 2/3 of Paris itself | 102 / 100% and 42 / 42%: NOT true | 71 / 75% and 63 / 55%: NOT true |

- "A capital" does not say which one: on its own it adds -0.3 to the lead, against 3.1-3.7 for France's push and 7.7-11.4 for Paris itself.
- Usual + Paris itself, without France: 100 / 10% right in Qwen, 86 / 57% in SmolLM2. So France's push matters most when the AI is least sure.
- Rule 3 is not very surprising: without anything that points to Paris, Paris can hardly win.
- Other kinds (no rules): languages 37-40% and past tense 41-48% push, plurals -5 to 24%, opposites -5 to 9%. For opposites "the kind" taken from the repeat question changes nothing in three of four cases (93-100% right).

*46, doubts (afterwards, no rules)*
- Is "Paris itself" just anything French? No: with the language as a third direction it stays (10.1 becomes 9.6 in Qwen, 11.4 becomes 11.3 in SmolLM2). A wrong capital gives 0.
- The last word also gets some Paris when it only has to repeat "France": 3.8 (Qwen) and 4.2 (SmolLM2) points, against 7.7-11.4 when we ask for the capital. So the correction after 40 went too far: some of Paris does come along whatever the question. How the scores of two different questions compare is not certain, though.
- With the country word frozen after layer 0, the lookers still bring nearly as much Paris (Qwen 5.3 instead of 5.7, SmolLM2 3.9 instead of 4.1). So nothing after layer 0 has to prepare it at the country word. The largest share comes from the same lookers that fetch France: layer 21 in Qwen, 26 and 27 in SmolLM2.

*The picture now for capitals:* the country word is ready after layer 0. Late on, the last word fetches from it: France, and with it already some Paris. The thinkers there add more Paris. What the question shares over all countries makes it a capital. France's overlap with Paris gives a last push.

*What it does NOT show*
- Where France becomes Paris. Two places are left: the first layer already puts something of Paris into the word, in a form we cannot read, or the lookers turn it while fetching.
- That these are the parts the AI "thinks" in. We chose the directions France and Paris.

**Experiments 47 and 48: open the lookers**

*Question from 46:* do the fetching lookers turn France into Paris, or was it already there? A looker passes on whatever it looks at through one fixed table of numbers, so the table can be taken out of the sentence. The 3 lookers that bring most of "Paris itself" were chosen on the countries, and judged on US states, never used before. The words came from "Yesterday my neighbour talked about Texas", after layer 0.

*A flaw caught before the first run:* leaving out only the direction of the word itself was not enough. In a test with made-up numbers, a noisy copy of the word then looked like a translation about half the time, because the other words come in through the average. Now the directions of all the words are left out.

| Rule, fixed beforehand | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. The 3 bring at least 50% of what all lookers bring (with / without examples) | 84 / 83%: true | 61 / **48%**: NOT true |
| 2. The tables give the state's own capital in at least 50% (3 random lookers at most half; luck 3%) | 58% (6%): true | **49%** (4%): NOT true |
| 3. Read straight from the word, without the tables: at most 20% | 0%: true | 3%: true |
| 4. The bare word through the tables (verdict) | 0%: layer 0 has to prepare the word | 11%: the same |
| 5. Without the own part of the 3 at least 50% of the state capitals are lost (with / without examples; 3 random) | 97 / 97% (1%): true | **46 / 18%** (0-2%): NOT true |

All rules hold in Qwen, three fail in SmolLM2, two of them by 1 or 2 points. So the claim does not hold in both as it was put. The lookers: Qwen layer 21 lookers 6 and 1, layer 20 looker 5; SmolLM2 layer 26 lookers 10 and 9, layer 27 looker 10. For the countries the tables give 95% and 77%.

*48, looking closer (afterwards, no rules)*
- SmolLM2 spreads the work: without its best 8 lookers 64-66% of the state capitals are lost, without 12 69-76%. More tables do not translate better, though (46-51%).
- The same tables on other facts: language 97% / 88%, plural 37% / 31%, past tense 13% / 11%, opposites 8% / 4% (3 random lookers 3-10%). So they are not general "answer" tables. They are good at names of places.
- Read out directly, against the whole word list, they give what goes with a name, not just the capital. Qwen: Japan gives Japanese, Tokyo, Osaka, Fuji; Egypt gives Cairo, Nile, Sinai, Alexandria; Texas gives Houston, Dallas, Austin; also Microsoft gives Azure, Christmas gives Santa, snow. SmolLM2: Egypt gives Nile, Coptic, Cairo, Giza; Shakespeare gives Macbeth. It fails for "doctor" in both and mostly for "Einstein". These words were picked by hand: examples, not a measurement.

*The picture now:* layer 0 puts the word into a form the later lookers can use. Late on, a few lookers fetch it, and their tables turn it into a bundle: the name itself, its people, its cities, its language. The question then makes the right one win ("a capital", 45), and thinkers add to it.

*What it does NOT show*
- That the fact is stored in the tables and not in layer 0. Layer 0 could write it in a code that only these tables can read. The two may each hold half.
- That the tables are enough: 58% and 49% are far above luck, but the AI itself gets nearly all of its own answers.

**Experiments 49 and 50: testing the translator on ordinary sentences**

*Question:* does what we read from the 3 lookers of 47 predict what the AI says next? Not chosen again. Reading = the 10 highest words of what they bring to the last word, minus their average. 2000 Wikipedia sentences per AI, never used before, cut at a random place. The rules count only answers that are rare and not yet in the sentence (675 and 669).

| Rule, fixed beforehand | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. At least 25% hits (3 random lookers at most half; another sentence's reading at most 2%) | 2% (1%; 0%): NOT true | 2% (2%; 0.1%): NOT true |
| 2. In the strongest quarter at least 50% hits | 6%: NOT true | 6%: NOT true |
| 3. Without what they bring at least 30% of the hits change, twice as many as misses | 62%, misses 9%: true | 38%, misses 7%: true |
| 4. Where the answer is not visible in the last word yet, at least 15% hits | 4%: NOT true | 2%: NOT true |

*It does NOT hold, by a wide margin.* Rule 3 rests on only about 15 hits per AI. By our own rule: no translator for the next word in ordinary text, however nice the examples of 48 were. Capitals are a special case, where the thing fetched is also the answer.
Reading the last word itself, just before these lookers, already shows the answer in 41% (Qwen) and 27% (SmolLM2) of these sentences. So most of the next word comes about elsewhere.

*50, looking closer (afterwards, no rules):* the readings looked like the topic: Greenland, ice, ocean; chess; Egypt, Sinai; Thailand, Bangkok. Checked with the rest of the article, which the AI has not seen:

| | Qwen | SmolLM2 |
|---|---|---|
| A word read stands in the sentence so far (in another sentence) | 38% (1%) | 25% (1%) |
| The same for 3 random lookers | 6% (1%) | 5% (1%) |
| New words read (not in the sentence) that stand elsewhere in its article (in another article) | 26% (6%) | 14% (6%) |
| The same in the strongest quarter | 37% (8%) | 25% (8%) |
| The same for 3 random lookers, all sentences | 12% (10%) | 11% (10%) |

So these lookers bring what the sentence is about, mostly places and peoples, also when the AI does not need it for the next word.

*What it does NOT show*
- That "the topic" is the right name. New words include other forms of words that are already there ("French" after "France"), and that makes 26% and 14% look better.
- That other lookers have nothing to say. We only tested three, chosen for capitals.
- That the AI uses the topic for something. That was not tested.

**Experiments 51 and 52: the topic**

*Question:* do the 3 lookers of 47 read the topic, and does the AI use it when it writes on? 2000 sentences per AI, never used before; only the quarter where the reading is strongest (624 in Qwen, 538 in SmolLM2). Everyday words and words that look like one already in the sentence do not count. Every sentence gets a partner from another article. Then the AI writes 25 pieces: untouched, with the average in the place of what the 3 lookers bring ("none"), or with what they brought in the partner's sentence ("swapped").

*Stopped twice on 25 December 2026* because the graphics card got too full and hot. After that only breaks, saving and memory use were changed, not the rules. The reading part of Qwen had already come in by then and came out the same again.

| Rule, fixed beforehand | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| 1. Words read stand in the own article at least 2 times as often as in the partner's, and 5 points more (random lookers at most half the difference) | 41.0% against 3.4% (random +2.6 points): true | 31.4% against 2.7% (+0.2): true |
| 2. "None": the lead of the own article in the words written falls by at least 25% (random at most half) | 36.0 to 31.8 points, 12% (random -0.8 points): NOT true | 34.0 to 31.0 points, 9% (-0.1): NOT true |
| 3. "Swapped": words written stand at least 5 points more often in the partner's article (random at most half) | +2.3 (margin 0.3 to 4.2; random -0.1): NOT true | +2.5 (margin 0.8 to 4.2; random -0.1): NOT true |

*So:* they do read the topic, in both AIs. By our rule the AI does NOT use it when writing on. The effects are not zero: small, in the expected direction, the same size in both AIs, with margins above 0, and absent with random lookers on average. So more like "a little" than "not at all".

*52, looking closer (afterwards, no rules)*
- Words read in the partner's sentence turn up in 4.3% / 3.7% of the swapped texts, against 0.2% / 0.7% untouched. So now and then the lookers do push their words into the text.
- "Swapped" takes the own article down further than "none": 46.6 to 43.8 to 40.1% in Qwen, 43.1 to 39.9 to 37.9% in SmolLM2 (that last step has a margin that reaches below 0).
- We thought that the topic might matter more where it does not stand in the sentence itself. No clear sign of that: the fall with "none" is 2.1 against 3.0 points in Qwen, 3.9 against 3.0 in SmolLM2.

*Why so little? (a hunch)* The words of the sentence are still there, and every other looker can go on reading them. We only changed 3 of them.

*What it does NOT show*
- That the topic does not matter to the AI. Only that these 3 lookers are not what keeps it on its subject.
- Anything about sentences where these lookers say little: only the strongest quarter was used.

**53. A first page of the dictionary: names for the small cells in the thinkers (Qwen only)**

The human's direction: show the numbers and what they stand for, as an explanation of what the AI is doing. A cell gets one number and adds its own fixed pattern that many times. For 10 questions we took the 5 cells at the last word that help the answer most (45 different cells). Claude named them from the text pieces that switch them on (articles A) and the words they push. Two blind judges got only names and pieces from other articles; half of the names were swapped. Rules fixed beforehand.

- The names as they were judged: `experiments/53_cell_names.json` (the experiment itself reads `data/cell_names.json`).
- Rule 1 NOT true: with the right name 65.4% of the pieces are judged right, with a wrong name 49.9% (difference 15.5 points, margin +10.4 to +21.0). The difference is there, but the bar was 75%.
- Rule 2 NOT true: only 18% of the cells (8 of 45) have a name that holds by itself (bar: half).
- Rule 3 true: the 5 cells found in wording 1, set to their average in wording 2, take away 64% of the chance of the answer. Comparable cells: -3% (nothing). It differs a lot: Juliet loses 3%, Paris 99%.
- The names that hold best are plain: "the", "and" (both layer 0, 16 of 16), numerals. Two cells marked "unclear" did well too (13 and 14 of 16): a vague name can fit.

Looked at afterwards (no rule, so a hint and not a finding):
- The names are too narrow or the test was too hard: a right name says "on" for 35% of the ON pieces and 4% of the OFF pieces (wrong name: 7% and 7%). Many ON pieces were barely on: "strongest 1%" is far too wide for a cell that only works at one word. By strength (share of the cell's ten strongest): 15%, 41%, 48%, 79% recognised; wrong names stay at 6-8%. The last group is only 34 pieces.
- Cell 119 of the last layer is among the five for 5 of the 10 answers. It pushes DOWN "____": it holds back a fill-in-the-blank line. Without it alone, "The capital city of France is" gets a blank line instead of Paris (57% -> 2%). It has nothing to do with France. For violin, coffee, time, much and Juliet it did nothing in wording 2. The name Claude gave it, about WHERE it is on, failed (6 of 16); what it DOES was on the sheet all along.
- Without the five cells of "violin" the AI says "guitar": still an instrument, although the cell that pushes "instruments" was among them.

Does NOT show: that these cells are all of the explanation (we took 5 out of about 117,000), that a cell has one meaning, or anything about other AIs. The 10 questions were easy ones the AI answers the same way in both wordings. The judges and the namer are all Claude.

Lessons: name what a cell DOES as well as where it is on. Choose ON pieces by strength (at least half of its peak), not by a fixed share.

**54. Second try: names for where a cell is on and for what it does (Qwen only)**

10 new questions, 50 new cells (none of 53), two names per cell. ON pieces are now at least half as strong as the cell's peak. What a cell does was tested by switching it off in unseen text and showing a blind judge its effect next to that of another cell at the same place. Four judges, wrong names as comparison, rules fixed beforehand.

- Rule 1 true, WHERE: right names 78.2%, wrong names 49.3% (difference +23.9 to +33.9 points; bar 75% and 15 points).
- Rule 2 NOT true, DOES: right names 71.0%, wrong names 52.9% (difference +9.8 to +25.8 points). Clearly above guessing, but below the bar of 75%.
- Rule 3 NOT true: 10 of 50 cells hold on both sides (bar 25). WHERE alone 25, DOES alone 16. Three cells (chemistry twice, nursing) had too few strong pieces in the unseen articles and count as failed.
- By our own rule: only the WHERE side is readable, for about half of the cells.
- The ten that hold: before a proper name (18/2750), "an" (17/2767), liquids (19/429), women (22/2592), a person's staff (21/4441), "New" (17/3005), year (17/303), organisations (18/2326), navy and sea (23/4540), concrete nouns after "the" (19/2972).
- Names as judged: `experiments/54_cell_names.json`.

Looked at afterwards (a hint, not a finding):
- The more a cell really changes, the better its DOES name works. Right name by how much of the chance moves: under 2%: 56%, 2-5%: 71%, 5-10%: 77%, 10-20%: 81%, above 20%: 95% (21 places). Wrong names 50-62%.
- The 10 tested cells I had marked "weak effect" before the test: 40%. The other 37: 79%.
- WHERE names are careful: "on" for 60% of the ON pieces and 4% of the OFF pieces (53: 35% and 4%).
- Cell 23/961 HOLDS BACK start/begin (8 of 8), like the blank-line cell of 53. Holding back seems to be a normal job in the last layer; 2 cells is not a count.

Does NOT show: that better names caused the rise from 65% to 78%; the pieces were also stronger, so easier. That the cells explain the answers (a cell is on in many places, and we read 5 per question). Anything about other AIs. Namer and judges are all Claude.

Weak spots of the test: a name could turn up twice in one book (at its own and at another cell), so a judge could notice the swapping; one snippet appeared twice; the judges leaned a little towards A (54% and 59%).

Lessons: only name what a cell does where it moves at least about 5% of the chance. Put right and wrong use of one name in different books.

**55. Explain one prompt: "The cat sat on the" -> mat (Qwen only)**

Prompt fixed beforehand. Score = log-chance of the answer; 0% = all ~117,000 cells at the last word at their average, 100% = the real run; the share is how much comes back when only some cells get their real value. The words before, the lookers and the cells at earlier words are left alone, so they are not explained here. All three rules fixed beforehand, all three NOT true:

- Rule 1 NOT true: the 30 cells with the largest effect bring back 31% of the score (bar 50%); 30 equally active cells 1%. Even 1000 cells: 62%. In 9 other prompts 30 cells bring back between -17% and 69%, and adding cells often makes it worse: they do not simply add up.
- Rule 2 NOT true: DOES, right names 67.0%, wrong names 52.3%, margin of the difference -4.5% to +33.0% (only 11 cells testable, so this says little). WHERE: 75.2% against 55.3% (26 cells).
- Rule 3 NOT true: no cell held on both sides, so the tested names explain 0% of the answer.
- The test was too narrow: DOES needed 8 places in the articles where the cell moves 5% of the chance. The cells that seem to matter most here (sitting, furniture) had none: nobody sits on anything in those articles.

Extra, after the fact (`55b_furniture_cells.py`; hints, no rule):
- Two cells, 19/1111 and 16/1411, switch on after someone sits or lies on something, and push bed, couch, sofa, chair, bench, stool. In 10 sentences written by hand before looking they were on every time; without them these words lose 70% of their chance (equally active cells: -3%). In 10 other sentences ending in "on the" they were off (average -3% and 1%).
- Switching off, later cells may react: the 30 off: mat 84% -> 3% (30 equally active: 79%), the AI says "cat" or "top". The three sitting cells off: 42% (equally active 82%).
- The same with later cells held at their real value: 44% and 74%. So a large part of what a cell does goes through later cells. In the last layer, where nothing comes later, both ways give the same (75%).

So: a few cells are NEEDED for "mat" (without them it is gone), but they are not ENOUGH (alone they do not make it). A list of cells is not an explanation; how they pass things on to each other is missing.

Does NOT show: why "mat" and not "couch" (the furniture cells push couch and chair, not mat in particular); anything about other AIs. The 30 were chosen on this same prompt, so "needed" is measured where we looked. Namer and judges are all Claude, and the hand-written sentences too.

Lesson: a name needs a test on text where its subject occurs. Write new sentences for a name, fixed before looking, next to the articles.

**57. More names for the page: just below the bar, so nothing was added (Qwen only)**

Asked by the human: translate more parts, so that more lights up on the page. The cells that help most in 60 everyday beginnings (120, of which 108 are on often enough). Three helpers described when each is on, at most 10 words, from articles A. Judged blind on articles B with exactly those words, as in 54. Rules fixed beforehand.

- Rule 1 NOT true: right names 72.5%, wrong names 51.2% (difference +18.2 to +24.2 points). The bar was 75%. By the rule, no new cell goes on the page.
- Rule 2 NOT true: 35 of 108 cells hold by themselves (bar 54). With wrong names 1 of 108 reaches 13 of 16, so those 35 are not just luck as a group.
- Rule 3 true: in 40 everyday beginnings that nobody had used, a judge picked the real description over that of a cell that was off there in 58 of 60 places (96.7%, margin 92% to 100%). New cells 36 of 36, cells already on the page 22 of 24.
- With the 35, something would light up in 38 of the 40 beginnings instead of 26 (2.2 cells each instead of 0.9).

What holds is mostly plain: single words (for, to, of, an, be, while, his/her) and broad subjects (traffic, ships and aircraft, elections, films, storms, sports results). Descriptions of the last rounds mostly fail.

Does NOT show: that the 35 explain any answer; many only say which word is there. Rule 3 was easy: two choices, and the other one was often plainly wrong; it covers 30 of the 72 cells. Namers and judges are all Claude.

Followed by 58: a second test of only the 35.

**58. Do the 35 names hold a second time? 30 do (Qwen only)**

The 35 of 57 were picked for their good scores, so they had to pass again: unused sentences from articles their first test had not used (and that the namers never saw), at most two pieces per article, two new judges, same words, same line. Rule written first, no third try.

- Rule 1 true: right names 88.4%, wrong names 49.8% (difference +34.5 to +42.3 points; bar 75% and 15 points).
- 30 of 35 pass again and went on the page (now 67 cells: 65 blind tested, 2 on own sentences only). One wrong name reached 13 of 16: "a or an" at the cell for "an", so nearly the right one.
- Dropped: first piece of a name (23/4729), technical descriptions (21/2843), damage and danger (20/2276), animals (21/1632), foreign-looking names (20/3427).
- On the page something now lights up in 38 of the 40 UNSEEN beginnings, 2.2 cells each (was 26, 0.9).

Surprise: hardly any fall back, 90.0% in the first test and 88.4% now. I had expected a drop because of the picking.

Does NOT show: that these cells explain answers; about a dozen of the 30 are about one particular word or small group of words (for, to, of, an, be, while, at, his/her). That single cells are the right place to look: 73 of the 108 tried could not be named well enough. The OFF pieces come from the cell's lowest half, which is the easy half. The older 35 blind-tested cells passed only once.

**59. How many of ALL cells can be named? About 29% in this round, see 62 (Qwen only)**

96 cells drawn at random, 4 per layer, so that not we but the draw decides. Named and judged as in 57, with 12 known cells mixed in unmarked. The stronger side of a cell is named. Rules fixed beforehand.

- Rule 1 true: 10 of the 12 known cells hold again, with new names. So the round could find a name that is there.
- Rule 2: BETWEEN. 28 of 96 hold, 67 do not, 1 was too rare to test. No wrong name reached 13 of 16. Share 29.2%, margin 17.9% to 38.9%. (FAR needed the low end above 50%, WRONG PLACE the high end below 25%.)
- Rule 3: we cannot tell. Random cells 24 of 82 (29%), the picked cells of 57 35 of 108 (32%), difference -3 points (margin -16 to +10). So picking useful cells did not clearly make naming easier.
- As a group: right names 72.4%, wrong names 49.6%; almost the same as 57.
- For 11 of the 28 a very plain rule ("a number", "starts with a capital") does as well as the name. Such a name is true but says little.

Looked at afterwards (a hint, no rule): the middle is nearly unreadable. Layers 0-7: 15 of 32 hold, 8-15: 2 of 32, 16-23: 11 of 32. Luck alone would give 2 or fewer in the middle about once in 4000. 57 had only 5 cells there, and none held. It fits a simple story (the words come in early, words go out late, and in between it is neither), but we have not tested that story. (62 did test the pattern: the middle is lower again, but far from unreadable.)

Does NOT show: that a cell without a name has no meaning; what cells do to an answer; that the 28 hold twice; anything about the weaker side, which reaches at least two thirds as far in 44 of the 96. The OFF pieces are the easy half. All helpers are Claude.

**60. Follow the chain from "sat" to furniture: it does not hold as a whole (Qwen only)**

The guess of 55 was wrong before we started: 16/4827 and 16/1411 are in the same layer, and cells of one layer cannot touch each other. Tested instead: both of them -> 19/1111 -> bed, couch, sofa, chair, bench, stool. 28 new pairs (sat/worked), 40 fixed rivals per link. A share is the part of the gap between the two sentences. Bar: 10% both when switching off and when putting in.

| Link | Off | In | Best rival (off, in) | Verdict |
|---|---|---|---|---|
| 1. sat (16/4827) -> 19/1111 | 0% | 1% | 7%, 2% | NOT true |
| 2. after sitting (16/1411) -> 19/1111 | 14% | 8% | 9%, 4% | NOT true, just missed |
| 3. 19/1111 -> furniture words | 19% | 38% | 6%, 16% | true |
| 4a. both early cells off -> furniture words | 5% | 13% (told only) | 3%, 7% | NOT true |

- 4b (does it go through 19/1111?) cannot be judged, because 4a failed. Told: 31%.
- 16/4827 does recognise sitting: strongly on in 16 of 16 sentences, and off in their partners. It just does nothing for the furniture cell. Knowing when a cell is on does not tell what it is good for.
- Even link 2 explains 14% of why the furniture cell is on. Where the rest comes from is unknown.
- Link 2 beat every rival both ways, so it is probably there but weak. By our rule it does not count.

A mistake, corrected AFTER the run: 16/4827 is on when its number goes DOWN, and the script checked for up. So link 1 was first called "cannot be judged". With the right direction it is "not true". Helper and reviewer both missed it. Measurements and bars did not change; a test now guards the direction.

Does NOT show: how "mat" is made, or why not "couch"; that other cells do not matter more. Link 3 was partly known from 55. Rivals are sometimes pushed further than they go in real life.

**61. Three cells that are on together: not shown to be easier to describe (Qwen only)**

The human's founding idea, in its simplest form. 21 of the cells that failed in 57, each with two others (from all 116,736) that tend to be on with it. Compared with FAKES (the same 63 cells dealt out so that they do not belong together) and with the 63 cells alone. 105 look-alike items, same blind test. Rules fixed beforehand.

| | Right | Wrong | Hold by themselves |
|---|---|---|---|
| Combinations | 75.0% | 50.6% | 7 of 21 |
| Fakes | 67.3% | 50.3% | 6 of 21 |
| Single cells | 72.6% | 50.6% | 19 of 63 |

- Rule 1 true: they also go together in unseen text. 60 of the 73 failed cells have such company.
- Rule 2 true, exactly on the bar (75%).
- Rule 3 NOT true: +7.4 points above fakes (margin -1.8 to +17.0; bar 10).
- Rule 4 NOT true: +2.4 points above their own cells (margin -3.9 to +9.2; bar 10).
- Rule 5 NOT true: -3.1 points against their best cell (margin -10.9 to +5.5).
- 2 combinations hold while none of their cells does (fakes: 0). Too few to say anything.

Cells that are on together mostly say the same thing, so putting them together adds little.

Does NOT show: that combinations carry no meaning. This is one form: three cells, on at the same time, added up. Cells that cancel each other, larger mixtures, and mixtures of the 896 numbers themselves (which did work for German, 02 and 03) are not tested here. Nor whether the AI uses these combinations. With 21, small differences cannot be seen.

**How we worked (59 to 61):** three researchers designed, one reviewer (the main Claude) checked the code before the run, fresh helpers named and judged. The review caught one unfair comparison (60: rivals drawn anew per sentence average out) and missed one direction mistake.

**62. Is the middle harder to read? Yes, but not unreadable (Qwen only)**

A fresh test of the hint of 59: 96 new random cells, 48 from layers 8-15 and 48 from the others, mixed in one blind round. Rules fixed beforehand.

- Rule 1 true, LOWER: middle 15 of 48 (31%), outer 25 of 48 (52%), difference -21 points (margin -38 to -1).
- Rule 2 NOT true: the middle is not below 25% (margin 20% to 45%). Verdict: HARDER, NOT UNREADABLE. The "2 of 32" of 59 was partly luck.
- Rule 3: DOUBT that it is about being in the middle. Middle cells push about half as hard (median 0.052 against 0.105 of the numbers already there) and stand out less (14 against 21). Next to outer cells that push as little, the difference is gone (-3 points); the same for standing out (-1). How often a cell is on, or whether it works on both sides, does not explain it.
- So: weak cells are harder to describe, and the middle has more of them. Which causes which, we do not know. Weak may also just be what "no describable meaning" looks like.

What it does to 59: this round gives about 45% for all cells (margin 35% to 56%), 59 gave 29%. Both together 37% (31% to 44%). The rounds differ more than chance easily explains, so the helpers or the draw matter too. Calculated afterwards.

Does NOT show: that unnamed cells have no meaning, or why the middle has weaker cells.

**63. Mixtures of all 896 numbers: clearly easier to read than cells (Qwen only)**

The founding idea again, now with the numbers a word holds after round 12 instead of cells. On 8000 sentences we solved for 128 weighted sums that are near nothing at most words and strong at a few, twice, on two halves of the articles. (This way of unmixing exists already: independent component analysis.) 52 of the 128 were found in both. In one blind round: 32 of those, 32 fakes (the same ingredients blended wrongly, on as often and nearly as strongly), 32 random cells from layers 8-15, 8 known cells. Judged on new articles. Rules fixed beforehand.

| | Right | Wrong | Hold by themselves |
|---|---|---|---|
| Mixtures | 86.3% | 50.0% | 23 of 32 |
| Fakes | 76.0% | 55.9% | 12 of 32 |
| Cells | 71.5% | 48.0% | 9 of 32 |
| Known cells | 89.1% | 50.0% | 7 of 8 |

- All five rules true: CLEARLY BETTER. Gain above cells +12.9 points (margin +6.4 to +19.1), above fakes +16.2 (margin +10.0 to +22.3); the bar was 10.
- What they say: a surname that completes a name; a conversion in brackets; who/which pointing back; first names; words for ending or losing; but/although; stated/noted that; the opponent in a match report. But also simply "the", "of", "in", a comma, an opening bracket.
- 12 of the 23 that hold are only one word, or a plain rule such as "a number" does as well. Without those, 11 of 32 mixtures are left, 7 of 32 cells and 7 of 32 fakes. In numbers of useful names the lead is small.

Tried to break it afterwards (hints, no rules):
- Without the one-word items: still +12.1 points above cells and +14.5 above fakes. Also without the plain-rule items: +10.5 (margin +2.5 to +18.8, only 14 mixtures) and +13.3.
- 20 of the 32 fakes were about brackets, conversions, dashes or scores (mixtures 4), because the strongest ingredients win in a blend. So wrong names often fitted other fakes, which lowers their gain. Without all of those: +11.4 (margin +4.8 to +17.7, only 12 fakes). Counting only right names: +10.4 above fakes, +14.8 above cells.
So the lead gets smaller but stays.

Does NOT show:
- That the AI USES these mixtures. Nothing was pushed or taken out. That is the next test.
- That most of what a word holds can be read. The mixtures were the ones found twice (52 of 128), the cells were any that switch on often enough. So we compare the more stable mixtures with random cells. And the 128 see only half of the differences.
- That other wrong mixtures would lose too: 30 of the 32 fakes are blends of 4.
- Anything about other rounds. Several mixtures may only say which word is there, which the numbers must hold anyway.

**The interface (`interface/`)**

A page to try the tools on any prompt. It is a tool, not an experiment: it adds no findings.
- *Live view (26 Dec 2026):* the human wanted to SEE the calculation, not read a guide. `/run` sends the state after every round as soon as it is ready: the 896 numbers of every word as squares, the guess so far, and which known cells are on. The page plays it slowly; the AI itself needs under a second.
- *The guess so far* reads the last word with the model's own last step, too early. In early rounds that is mostly nonsense, and the page says so. (This way of reading exists already elsewhere.)
- *Known cells:* `experiments/56_dictionary_for_the_page.py` writes `interface/dictionary.json` (58 `add` puts the 30 of 57 back in, run it after 56): the 35 cells of 54 and 55 whose WHERE name passed the blind test, plus the two furniture cells (own sentences only). On = at least half its usual peak; that line was chosen for the page, not tested. What a cell pushes is only shown where that passed too. A cell can light up in the wrong place: "the word on" also lights at "the". So the page says "What we think we recognise".
- *Which words matter:* one word at one stage is replaced by the average of what the model holds over 80 ordinary sentences. We show how much of the chance of the first answer word is lost. An average is a rough blank: the model may never hold it in real life. A chance that goes UP is shown as 0.
- *Swap:* the same swap as in 11, for one word. The human predicts first.
- *Written for newcomers:* the page says "cover" for blank out and "after n rounds" for stage n. Someone who knew nothing about the project (an AI helper playing that role, not a real person) read the text and told us where it got lost.
- *Small parts* (from 55) only for exactly "The cat sat on the": groups of the 30 cells can be switched off live, next to 30 equally active ones. The page calls cells "small parts" and layer n "round n+1". It shows for every description whether it passed, failed or could not be tested, and says that nearly all of the guess is unexplained. The first version called the 31% of 55 "explained"; it is only what comes back. `experiments/55c_cells_for_the_page.py` writes `interface/cells.json`.
- *Explanations* only for "The capital city of ... is called" with the 30 countries from 13. The first version also explained "The capital city of banana is called" as if we had tested it. Now a test guards this.

**Ideas for later**
- Does the AI use the mixtures of 63? Take one out or push it in, and see whether the next words change the way its description says, against equally large changes with fakes. Rule beforehand. First choose those that are more than one word.
- How do mixtures of one round follow from those of the round before (63)? That would be the first real look at the calculating.
- Repeat 63 at an early and a late round, and with a search that covers more than half of the differences.
- Second test for the 28 random cells that held once (59), as in 58. Those that pass can go on the page.
- What does switch on the furniture cell 19/1111 (60)? Named cells explain at most 14%. Look for the parts that do, on new sentences, instead of guessing from names.
- Measure the second score: predict from our descriptions alone what the AI does on new sentences, against the same prediction with the descriptions mixed up.
- Why mat and not couch (55)? Probably the cat: compare with "The man sat on the".
- Test names on sentences written for the name before looking, by someone who does not see the cell (55).
- DOES names only for places where the cell moves at least 5% of the chance, on new cells (54).
- Predict from the names of the cells what the AI says when they are switched off (like the blank line for 119), written down before looking.
- Combinations of cells in other forms than 61 (three that are on together): cells that cancel each other, or larger mixtures.
- What does keep the AI on its subject (51)? Find ALL lookers that read the topic (choose on half of the articles, judge on the other half) and swap them together. Rule beforehand.
- The topic reader works on ordinary text in two AIs (51): show it in the interface, with how strongly it speaks.
- Long runs: `cool.py` takes breaks and stops at 82 degrees. Use `rest()` between batches in every new experiment.
- The next word is often visible in the last word itself before these lookers (41% / 27%). Read the last word stage by stage on ordinary sentences: when does the answer appear, and which part brings it?
- Do other lookers have their own subject (people, plurals, opposites)? Same method, choose on one half of the words, judge on the other.
- Compare taking something out with a random piece that reaches equally far into the ANSWER, not only with one of the same size (44).
- Always use at least two wordings before saying anything about "how the AI does it" (41, 42).
- The brake (35): is the always-on part simply "the stronger, the more it is lowered"? Then we could predict it from the odds alone, and what is left would be the part that knows the sentence.
- Repeat 32 (habit and special piece of the late group) in SmolLM2.
- What is in the special piece of thinkers 19 to 22? Can we tell from it which word it lifts, before looking at the answer?
- The habit: is it one push, or several for different situations (after a comma, in the middle of a word)?
- Repeats: which parts fetch the earlier word? Can we switch that off and predict what the model says instead?
- Repeat the second run of 12 with a wording that the model really answers.
- How do thinkers 21, 22 and 23 combine "Germany" and "capital" into "Berlin"? Is there something like a stored fact in there that we can point at, change, and predict the effect of?
- Test the hunch about routes with several wordings and equal lengths, decided beforehand.
- Two checks before we call these ingredients the AI's own: push them, and compare with plain word counting.
- Let the human take the quiz.
- What is in the unexplained 71%?
- The calculating: can we predict an ingredient at one stage from the ingredients at the stage before?
- Where does the model keep who does what to whom? Averages and the last token both miss it. Look at the separate words instead: what differs on "Hund" when the dog bites and when it is bitten?
- How few numbers does the recipe need before the switch stops working?
- Does a stronger or different mix give Danish, which sits close to German?
