"""Do the 3 lookers of 47 read the topic, and does the AI use it when it writes on?

Reading, as in 49: the 10 highest words of what they bring, minus their average.
New sentences, never used before. Only those in the strongest quarter of the
readings (border from the 1000 other sentences): elsewhere nothing much is said.
Counted are words that
  - have 4 letters or more and stand in at most 10% of all articles, and
  - do not look like a word already in the sentence: not the same first 3
    letters, and less than 60% the same ("French" after "France" is out).
Own article = the rest of the article, which the AI has not seen. Every sentence
gets a partner from another article, with an article about as long.

Writing on: 25 pieces, always the most likely one. At every new word the 3 lookers
  untouched  bring what they bring
  none       bring their average
  swapped    bring what they brought at the end of the partner's sentence
The same with 3 random other lookers of the second half (3 sets).

Rules, fixed before running, needed in BOTH models. All margins are 95%, by
drawing the sentences again 2000 times.
  1. They read the topic: words read stand in the own article >= 2 times as often
     as in the partner's, and >= 5 points more. For random lookers the difference
     in points is at most half as large.
  2. The AI needs it: lead = how much more often the words WRITTEN stand in the
     own article than in the partner's. With "none" the lead falls by >= 25% of
     itself, the margin of the fall stays above 0, and with random lookers it
     falls at most half as much.
  3. The AI follows it: with "swapped" the words written stand >= 5 points more
     often in the PARTNER's article than untouched, the margin stays above 0, and
     with random lookers it is at most half as much.
"Uses the topic" = rule 3. Rule 2 alone can fail because other lookers also bring it.
Rule 3 does not show how: the lookers may simply push the words themselves.

A stopped run goes on where it was: delete data/topic_*.pt to start again.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/51_the_topic.py
"""

import importlib
import random
import re
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import torch

from cool import rest, temperature
from lab import STAGES, START, device, model, tokenizer
from parts import HEADS, SIZE, layers
from which_model import NAME, SAVES

m = importlib.import_module("49_test_the_translator")
USED, NEW, PIECES, SETS = 6000, 2000, 25, 3  # 33, 35 and 49 used the first 6000


def words_of(text):
    return re.findall(r"[^\W\d_]{4,}", text.lower())


def alike(a, b):
    return a[:3] == b[:3] or SequenceMatcher(None, a, b).ratio() >= 0.6


def count(words, seen, rare):
    """The different words that count: rare enough, and not like a word already in the sentence."""
    return {w for w in set(words) if w in rare and not any(alike(w, x) for x in seen)}


def share(tables, which):
    """tables: per sentence (words counted, in the own article, in the partner's)"""
    total = tables[which].sum(0).double()
    return total[1:] / total[0]


def margin(what, many):
    """95% margin of a number that is calculated from a choice of sentences."""
    g = torch.Generator().manual_seed(0)
    return torch.stack([what(torch.randint(many, (many,), generator=g)) for _ in range(2000)]).quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()


@torch.no_grad()
def write_on(rows, given, lookers):
    """Let the AI write on. given: [sentence, layer, looker, number], what these lookers bring at every new word."""
    texts, by_length, by_layer = [None] * len(rows), defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        by_length[len(r)].append(i)
    for n, h in lookers:
        by_layer[n].append(h)
    for where in by_length.values():
        for at in range(0, len(where), 24):
            some, handles = where[at : at + 24], []

            def put(n, which):
                now = given[some][:, n].to(device)

                def hook(_m, args):
                    new = args[0].clone()
                    for h in which:
                        new[:, -1, h * SIZE : (h + 1) * SIZE] = now[:, h]
                    return (new, *args[1:])
                return hook

            for n, which in by_layer.items():
                handles.append(layers[n].self_attn.o_proj.register_forward_pre_hook(put(n, which)))
            try:
                ids = torch.tensor([rows[i] for i in some], device=device)
                out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=PIECES, do_sample=False, pad_token_id=START)
            finally:
                for h in handles:
                    h.remove()
            for i, t in zip(some, tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)):
                texts[i] = t
            rest()
    return texts


def articles(rows):
    """Per sentence: its article's number, the words so far, and all words of the rest of the article. And the words that are rare."""
    texts, starts = defaultdict(list), defaultdict(list)
    for a, t in importlib.import_module("08_ordinary_text").sentences():
        texts[a].append(t)
        starts[t[:25]].append((a, t))
    often = Counter(w for t in texts.values() for w in set(words_of(" ".join(t))))
    rare = {w for w, c in often.items() if c <= len(texts) / 10}
    out = []
    for r in rows:
        so_far = tokenizer.decode(r)
        a, t = next(x for x in starts[so_far[:25]] if x[1].startswith(so_far))
        out.append((a, set(words_of(so_far)), set(words_of(" ".join(x for x in texts[a] if x != t) + " " + t[len(so_far):]))))
    return out, rare


def partners(info):
    """For every sentence one from another article, with an article about as long. Everyone is a partner once."""
    order = sorted(range(len(info)), key=lambda i: (len(info[i][2]), info[i][0]))
    for step in range(5, len(order)):
        out = {i: order[(k + step) % len(order)] for k, i in enumerate(order)}
        if all(info[i][0] != info[j][0] for i, j in out.items()):
            return [out[i] for i in range(len(info))]


def prepare():
    """The sentences in the strongest quarter, and what the lookers bring there. Saved, so that a stopped run can go on."""
    saved = SAVES / "topic_sentences.pt"
    if saved.exists():
        return torch.load(saved, weights_only=False)
    m.second.SENTENCES = USED + NEW
    sets, _ = m.second.sentences_for(m.lab)
    fresh = sets["judge"][USED:]
    print(f"{NAME}: {len(fresh)} sentences never used before", flush=True)
    other, s = m.collect(sets["averages"][-1000:]), m.collect(fresh)
    lookers, usual = m.LOOKERS[NAME], other["looks"].mean(0)
    # In small batches: a score for every word of the list, for all sentences at once, fills the graphics card
    loudness = lambda looks: torch.cat([m.reading(m.brings(x, usual, lookers)).max(-1).values.cpu() for x in looks.split(200)])
    strong = (loudness(s["looks"]) >= loudness(other["looks"]).quantile(0.75)).nonzero()[:, 0]
    out = [s["rows"][i] for i in strong.tolist()], s["looks"][strong].clone(), usual
    torch.save(out, saved)
    return out


def main():
    rows, looks, usual = prepare()
    lookers = m.LOOKERS[NAME]
    info, rare = articles(rows)
    pair = partners(info)
    many = len(rows)
    rng = random.Random(51)
    pool = [(n, h) for n in range(STAGES // 2, STAGES) for h in range(HEADS) if (n, h) not in lookers]
    chance = [rng.sample(pool, 3) for _ in range(SETS)]

    def table(texts):
        out = []
        for i, t in enumerate(texts):
            words = count(words_of(t), info[i][1], rare)
            out.append((len(words), len(words & info[i][2]), len(words & info[pair[i]][2])))
        return torch.tensor(out)

    def read(which):
        top = [t for x in looks.split(200) for t in m.reading(m.brings(x, usual, which)).topk(m.TOP).indices.tolist()]
        return table([" ".join(tokenizer.decode(x) for x in row) for row in top])

    everyone = torch.arange(many)
    print(f"{many} in the strongest quarter, {len({a for a, _, _ in info})} articles\n\n{'words read':34}{'counted':>9}{'own article':>13}{'partner':>9}")
    gaps = []
    for name, which in [("the 3 lookers", lookers)] + [(f"random {i + 1}", c) for i, c in enumerate(chance)]:
        t = read(which)
        own, partner = share(t, everyone).tolist()
        gaps.append((own, partner))
        print(f"{name:34}{t[:, 0].sum():9}{own:13.1%}{partner:9.1%}", flush=True)

    average, swapped = usual.expand(many, -1, -1, -1), looks[pair]
    torch.cuda.empty_cache()
    versions = {"untouched": (looks, []), "none": (average, lookers), "swapped": (swapped, lookers)}
    for i, c in enumerate(chance):
        versions |= {f"none, random {i + 1}": (average, c), f"swapped, random {i + 1}": (swapped, c)}
    saved = SAVES / "topic_texts.pt"
    texts = torch.load(saved) if saved.exists() else {}
    for k, (given, which) in versions.items():
        if k not in texts:
            began = time.monotonic()
            texts[k] = write_on(rows, given, which)
            torch.save(texts, saved)
            print(f"   (written: {k}, {time.monotonic() - began:.0f} s, {temperature() or 0:.0f} degrees)", flush=True)
    texts = {k: texts[k] for k in versions}
    tables = {k: table(t) for k, t in texts.items()}
    torch.save({"texts": texts, "tables": tables, "rows": rows, "pair": pair}, SAVES / "topic.pt")
    print(f"\n{'words written':34}{'counted':>9}{'own article':>13}{'partner':>9}{'lead':>8}{'text changed':>15}")
    for k, t in tables.items():
        own, partner = share(t, everyone).tolist()
        print(f"{k:34}{t[:, 0].sum():9}{own:13.1%}{partner:9.1%}{own - partner:8.1%}{sum(a != b for a, b in zip(texts[k], texts['untouched'])) / many:15.0%}")

    lead = lambda k, w: share(tables[k], w)[0] - share(tables[k], w)[1]
    fall = lambda k: lambda w: lead("untouched", w) - lead(k, w)
    rise = lambda k: lambda w: share(tables[k], w)[1] - share(tables["untouched"], w)[1]
    f, r = fall("none")(everyone).item(), rise("swapped")(everyone).item()
    f_luck = sum(fall(f"none, random {i + 1}")(everyone).item() for i in range(SETS)) / SETS
    r_luck = sum(rise(f"swapped, random {i + 1}")(everyone).item() for i in range(SETS)) / SETS
    fm, rm = margin(fall("none"), many), margin(rise("swapped"), many)
    whole = lead("untouched", everyone).item()
    gap, gap_luck = gaps[0][0] - gaps[0][1], sum(a - b for a, b in gaps[1:]) / SETS
    print(f"\n1. Read: {gap:+.1%} more in the own article, {gaps[0][0] / gaps[0][1]:.1f} times as often. Random lookers {gap_luck:+.1%}")
    print(f"2. None: the lead of {whole:.1%} falls by {f:.1%} (margin {fm[0]:+.1%} to {fm[1]:+.1%}), that is {f / whole:.0%} of it. Random lookers {f_luck:.1%}")
    print(f"3. Swapped: the partner's article {r:+.1%} (margin {rm[0]:+.1%} to {rm[1]:+.1%}). Random lookers {r_luck:+.1%}")
    ok = [gap >= 0.05 and gaps[0][0] >= 2 * gaps[0][1] and gap_luck <= gap / 2, f >= 0.25 * whole and fm[0] > 0 and f_luck <= f / 2, r >= 0.05 and rm[0] > 0 and r_luck <= r / 2]
    print(f"\n-> {NAME}: " + ", ".join(f"rule {i} {'true' if x else 'NOT true'}" for i, x in enumerate(ok, 1)))


if __name__ == "__main__":
    main()
