"""Writes interface/dictionary.json: the small cells we can recognise, for the live view on the page.

No new findings. In it: every cell of 54 and 55 whose description of WHEN it is on passed the
blind test (>= 13 of 16, better than with a wrong name), and the two furniture cells, which were
only tried on sentences of our own (55b). WHAT it does is only given where that was tested too.
The short words for the page are ours; the full descriptions are in 54/55_cell_names.json.

Run from the project folder, after 54 and 55:
    .venv/Scripts/python.exe experiments/56_dictionary_for_the_page.py
"""

import importlib
import json
from pathlib import Path

import torch

m = importlib.import_module("54_names_for_what_cells_do")
SAVES = m.SAVES
OWN = {"19/1111", "16/1411"}
SHORT = {  # when it is on | what it pushes (only shown where that was tested)
    "9/3721": "the very beginning of a sentence", "7/87": "records and extremes: highest, largest, most",
    "18/2750": "a name is about to come | the beginning of a name", "17/2767": "the word “an” | words that start with a vowel",
    "19/429": "liquids and wet things | water, blood, oil", "21/3454": "insects and other small animals",
    "20/2844": "women: wife, mother, daughter", "22/2592": "women and their names | women's names, “she”",
    "21/4441": "someone who serves another person | personal, private, men, coach", "23/1121": "inside a year or a name that has just begun",
    "18/571": "opposites: left and right, top and bottom", "13/2217": "titles, names and foreign words",
    "8/3604": "“and” between two similar things", "21/658": "sudden or violent actions", "17/3005": "“New” in a name | York, Zealand, England",
    "17/303": "things that belong to a year | year, decade, century", "20/3801": "“New”, or a number of years",
    "1/2678": "official names: National, State, US", "18/2326": "organisations | of, International, countries",
    "2/92": "the word “of”", "1/1852": "after a nationality: American, British", "20/340": "sea, coast and storms",
    "23/4540": "navy, ships and the sea | naval, ships, sailing", "19/2972": "“the” before a specific thing | concrete things: ground, car, house",
    "20/2895": "the body and what is inside it",
    "16/4166": "a small word inside a formal name", "0/2290": "the word “the”", "17/3459": "a small word before someone's own thing: his, its",
    "16/2067": "“the” in a title or a set phrase", "6/3451": "“the” in stories about sport, film or media",
    "16/1057": "something that lies on or hangs on a surface", "2/3818": "the word “on”", "18/3645": "something mounted or sitting on a base",
    "18/610": "guns and other weapons", "23/3678": "songs and concerts, or a word that has just begun",
    "19/1111": "someone sits or lies on something | bed, couch, sofa, chair", "16/1411": "the place where someone sits or lies | bench, sofa, chair",
}


def passed(which, size_where=16):
    """Per cell: which of its two descriptions passed the blind test."""
    key, out = json.loads((SAVES / f"quiz{which}_key.json").read_text()), {}
    for part, needed in (("where", 13), ("does", 7)):
        said = []
        for book in (0, 1):
            a = json.loads((SAVES / f"quiz{which}_answers_{part}_{book}.json").read_text())
            a = [a[str(i)] for i in range(len(key[part]))]
            said.append([[int(i + 1 in x) for i in range(size_where)] for x in a] if part == "where" else a)
        for v, x in zip(key[part], m.marks(key[part], said)):
            label = key["cells"][v["cell"]] if "cells" in key else v["cell"]
            out.setdefault(label, {})[part] = x[0] >= needed and x[0] > x[1]
    return out


def main():
    out = []
    for which in (54, 55):
        s, ok = torch.load(SAVES / f"cells_{which}.pt"), passed(which)
        for k, (cell, sign) in enumerate(s["signs"].items()):
            label = f"{cell[0]}/{cell[1]}"
            if not (ok.get(label, {}).get("where") or label in OWN):
                continue
            mid, peak = m.scale(s["sides"][0][0][:, k] * sign)
            when, _, pushes = SHORT[label].partition(" | ")
            tested = ok.get(label, {}).get("does") or label in OWN
            assert bool(pushes) == bool(tested), label  # nothing on the page that was not tested
            out.append({"layer": cell[0], "cell": cell[1], "sign": sign, "mid": mid, "peak": peak,
                        "when": when, "pushes": pushes, "test": "own" if label in OWN else "blind"})
    assert len(out) == len(SHORT) == len({(c["layer"], c["cell"]) for c in out}), len(out)
    Path("interface/dictionary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(len(out), "cells")


if __name__ == "__main__":
    main()
