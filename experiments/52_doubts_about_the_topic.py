"""A closer look after 51, without rules, from the saved texts (no graphics card needed).

  A  Do the lookers push their own words into the text? How many of the words
     READ in the partner's sentence are written, untouched and swapped?
  B  Swapped takes away the own topic as well as adding another. How far does the
     own article fall, and is that more than with "none"?
  C  Where is it strongest? The same split by whether a word READ in the sentence
     itself already stands in the sentence (then the topic is there to be read
     again by other parts), and for the first and second half of what is written.

Run from the project folder:
    $env:LAB_MODEL = "name of the folder in models"   (leave out for Qwen2.5-0.5B)
    .venv/Scripts/python.exe experiments/52_doubts_about_the_topic.py
"""

import importlib

import torch

from lab import tokenizer
from which_model import NAME, SAVES

t = importlib.import_module("51_the_topic")


def main():
    saved = torch.load(SAVES / "topic.pt", weights_only=False)
    rows, looks, usual = t.prepare()
    texts, pair, many = saved["texts"], saved["pair"], len(rows)
    info, rare = t.articles(rows)
    top = [x for part in looks.split(200) for x in t.m.reading(t.m.brings(part, usual, t.m.LOOKERS[NAME])).topk(t.m.TOP).indices.tolist()]
    read = [set(t.words_of(" ".join(tokenizer.decode(x) for x in row))) for row in top]
    seen = [set(t.words_of(tokenizer.decode(r))) for r in rows]
    everyone = list(range(many))

    print(f"{NAME}\nA. texts with at least one word read in the partner's sentence (not in the own sentence)")
    for k in ("untouched", "none", "swapped", "swapped, random 1", "swapped, random 2", "swapped, random 3"):
        print(f"   {k:20}{sum(bool((read[pair[i]] - seen[i]) & set(t.words_of(texts[k][i]))) for i in everyone) / many:6.1%}")

    def table(k, half=None):
        out = []
        for i in everyone:
            w = texts[k][i]
            if half is not None:
                w = w[: len(w) // 2] if half == 0 else w[len(w) // 2 :]
            c = t.count(t.words_of(w), info[i][1], rare)
            out.append((len(c), len(c & info[i][2]), len(c & info[pair[i]][2])))
        return torch.tensor(out)

    inside = torch.tensor([any(t.alike(a, b) for a in read[i] for b in seen[i]) for i in everyone])
    groups = {"all": torch.arange(many), "topic word in the sentence": inside.nonzero()[:, 0], "not in the sentence": (~inside).nonzero()[:, 0]}
    print(f"B, C. {'own article / partner':>40}" + "".join(f"{k:>18}" for k in ("untouched", "none", "swapped")))
    for name, w in groups.items():
        print(f"   {name + f' ({len(w)})':43}" + "".join(f"{f'{a:.1%} / {b:.1%}':>18}" for a, b in (t.share(table(k), w).tolist() for k in ("untouched", "none", "swapped"))))
    for h, name in enumerate(("first half of the text", "second half")):
        print(f"   {name:43}" + "".join(f"{f'{a:.1%} / {b:.1%}':>18}" for a, b in (t.share(table(k, h), groups["all"]).tolist() for k in ("untouched", "none", "swapped"))))
    d = {k: table(k) for k in ("untouched", "none", "swapped")}
    fall = lambda a, b: lambda w: t.share(d[a], w)[0] - t.share(d[b], w)[0]
    for a, b in (("untouched", "none"), ("none", "swapped")):
        low, high = t.margin(fall(a, b), many)
        print(f"   own article, {a} minus {b}: {fall(a, b)(groups['all']):+.1%} (margin {low:+.1%} to {high:+.1%})")


if __name__ == "__main__":
    main()
