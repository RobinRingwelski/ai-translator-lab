"""Puts what 55 found into interface/cells.json, so the page needs none of the large files in data/.

Run after 55 (all four steps), from the project folder:
    .venv/Scripts/python.exe experiments/55c_cells_for_the_page.py
"""

import importlib
import json
import random
from pathlib import Path

import torch

m = importlib.import_module("55_explain_a_prompt")
SITTING = [(16, 4827), (16, 1411), (19, 1111)]  # the cells for sitting and what to sit on (55b)
CHECKED = [(16, 1411), (19, 1111)]  # these two were also tried on 20 sentences written by hand (55b)


def verdict(marks, needed):
    return "not tested" if marks is None else "held" if marks[0] >= needed and marks[0] > marks[1] else "failed"


def main():
    s = torch.load(m.PLACE)
    names, key = json.loads(m.NAMES.read_text(encoding="utf-8")), json.loads((m.SAVES / "quiz55_key.json").read_text())
    marks = {}
    for part, size in (("where", 2 * m.ON), ("does", m.ON)):
        said = []
        for book in (0, 1):
            a = json.loads((m.SAVES / f"quiz55_answers_{part}_{book}.json").read_text())
            a = [a[str(i)] for i in range(len(key[part]))]
            said.append([[int(i + 1 in x) for i in range(size)] for x in a] if part == "where" else a)
        marks[part] = {v["cell"]: x for v, x in zip(key[part], m.c54.marks(key[part], said))}
    ids, got, chance, slopes, answer = m.look(s["text"])
    order, _ = m.ranked(ids, got, s["usual"], slopes, answer, chance)
    share = m.shares(ids, got, s["usual"], answer, [s["cells"], order[:1000]])[0]
    label = lambda c: f"{c[0]}/{c[1]}"
    cell = lambda c: {"layer": c[0], "cell": c[1], "usual": s["usual"][c].item()}
    out = {
        "prompt": s["text"], "back": {"30": round(share[0], 2), "1000": round(share[1], 2)},
        "cells": [{**cell(c), **names[label(c)], "sitting": c in SITTING, "checked": c in CHECKED,
                   "where_test": verdict(marks["where"].get(label(c)), 13), "does_test": verdict(marks["does"].get(label(c)), 7)} for c in s["cells"]],
        "just_as_active": [cell(c) for c in m.equally_active(s["got"], s["usual"], s["cells"], random.Random(56))],
    }
    Path("interface/cells.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(out["back"], len(out["cells"]), "cells")


if __name__ == "__main__":
    main()
