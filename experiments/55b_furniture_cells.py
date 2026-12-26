"""Extra to 55 (after the fact, changes none of its rules): do the two furniture cells do what their name says?

They could not be tested on the unseen articles: nobody sits on anything there. So here are
sentences written by hand before looking. The words come from the names, fixed in 55.
Expected: in SIT the cells are on, and setting them to their average lowers the furniture words
together, more than equally active cells do. In OTHER (also ending in "on the") they are not on.
"""

import importlib
import random

import torch

m = importlib.import_module("55_explain_a_prompt")
b = m.b

SIT = ["The old man sat down on the", "She fell asleep on the", "The children were sitting on the", "He was tired and lay down on the",
       "My grandmother always sits on the", "The dog jumped up and lay on the", "They sat next to each other on the", "He spent the evening lying on the",
       "The guests were seated on the", "She put the baby down on the"]
OTHER = ["The answer is written on the", "He works on the", "The ship sailed on the", "She put her name on the", "The police kept an eye on the",
         "It all depends on the", "The band played on the", "He turned on the", "The report is based on the", "They agreed on the"]
WORDS = [" bed", " couch", " sofa", " chair", " bench", " stool"]
CELLS = [(19, 1111), (16, 1411)]
SITTING = CELLS + [(16, 4827)]


def cat():
    """The cat sentence with cells switched off, in two ways: later cells may react, or are held at their real value."""
    s, rng = torch.load(m.PLACE), random.Random(56)
    usual, got, ids, a, thirty = s["usual"], s["got"], s["ids"], s["answer"], s["cells"]
    last = [(23, c) for n, c in thirty if n == 23]
    top = lambda x: ", ".join(f"{b.spell(i)!r} {x[i].exp():.0%}" for i in x.topk(5).indices.tolist())

    def held(some):
        v = got.clone()
        for c in some:
            v[c] = usual[c]
        return v

    for name, some in (("only last-layer cells (both ways must agree)", last), ("the three sitting cells", SITTING), ("the 30", thirty)):
        others = [m.equally_active(got, usual, some, rng) for _ in range(20)]
        free = b.with_cells(ids, [{c: usual[c] for c in x} for x in [some] + others])
        fixed = torch.cat([m.with_all(ids, torch.stack([held(x) for x in part])) for part in ([some], others[:10], others[10:])])
        for way, x in (("later cells react", free), ("later cells held ", fixed)):
            o = x[1:, a].exp()
            print(f"{name}, {way}: mat {x[0, a].exp():.0%}; equally active {o.mean():.0%} (lowest {o.min():.0%}) | {top(x[0])}")

if __name__ == "__main__":
    cat()
    s, rng = torch.load(m.PLACE), random.Random(55)
    usual, cat = s["usual"], s["got"]
    ids_of = [b.tokenizer(w).input_ids for w in WORDS]
    assert all(len(i) == 1 for i in ids_of)
    furniture = [i[0] for i in ids_of]
    for name, some in (("SIT", SIT), ("OTHER", OTHER)):
        total = []
        for text in some:
            ids, got, chance, _, _ = m.look(text)
            on = [((got[c] - usual[c]) / (cat[c] - usual[c])).item() for c in CELLS]
            sets = [CELLS, CELLS[:1], CELLS[1:]] + [m.equally_active(got, usual, CELLS, rng) for _ in range(10)]
            after = b.with_cells(ids, [{c: usual[c] for c in x} for x in sets]).exp()[:, furniture].sum(1)
            before = chance.exp()[furniture].sum()
            lost = (1 - after / before).tolist()
            total.append((*on, *lost[:3], sum(lost[3:]) / 10))
            print(f"{text!r}: on at {on[0]:.0%} / {on[1]:.0%} of the cat sentence; furniture {before:.1%}, lost {lost[0]:.0%}, others {total[-1][-1]:.0%}")
        x = torch.tensor(total).mean(0).tolist()
        print(f"{name}: on {x[0]:.0%} / {x[1]:.0%}; furniture lost: both {x[2]:.0%}, 19/1111 {x[3]:.0%}, 16/1411 {x[4]:.0%}, equally active cells {x[5]:.0%}\n")
