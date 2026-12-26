"""Tests for the interface: does it show what the model really does?"""

import base64
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "interface"))

import engine
from lab import STAGES, device, read, tokenizer
from server import make_server

FRANCE = "The capital city of France is called"


def look(prompt):
    """The whole live calculation at once."""
    start, *rounds, end = engine.run(prompt)
    shown = [r for r in rounds if "needed" in r]
    return {**start, "all": rounds, "end": end, "next": end["next"], "stages": [r["round"] for r in shown], "inside": [r["needed"] for r in shown]}


def test_chances_are_the_models_own():
    _, chance = read(torch.tensor([tokenizer(FRANCE).input_ids], device=device))
    shown = look(FRANCE)["next"]
    assert shown[0]["word"] == " Paris"
    assert shown[0]["chance"] == pytest.approx(chance[0].exp().max().item(), abs=1e-3)


def test_words_put_back_together_give_the_prompt():
    for text in (FRANCE, "Der alte Mann aß Käse.", "你好吗"):
        assert "".join(w["text"] for w in look(text)["words"]) == text


def test_every_round_is_shown_with_the_real_numbers():
    ids = torch.tensor([tokenizer(FRANCE).input_ids], device=device)
    held, seen = read(ids)[0][0], look(FRANCE)
    assert [r["round"] for r in seen["all"]] == list(range(STAGES)) and seen["end"]["round"] == STAGES
    for r in (seen["all"][0], seen["all"][13]):
        real, drawn = held[r["round"]].cpu(), torch.frombuffer(bytearray(base64.b64decode(r["picture"])), dtype=torch.int8).view(ids.shape[1], -1)
        assert drawn.shape == real.shape and r["first"][4] == pytest.approx(real[4, :5].tolist(), rel=0.06)
        big = drawn.abs() > 3
        assert (drawn.sign() == real.sign())[big].all()


def test_reading_the_last_round_gives_the_real_answer():
    """The early reading uses the model's own last step, so after all rounds it must be what the model says."""
    ids = tokenizer(FRANCE).input_ids
    held, chance, _ = engine.one_pass(ids)
    assert engine.guess_now(held[0, STAGES, -1])[0] == engine.top(chance, 1)[0]
    assert torch.allclose(chance.exp(), read(torch.tensor([ids], device=device))[1][0].exp(), atol=1e-5)


def test_known_parts_light_up_where_they_should():
    def on(text):
        return {(r["round"], p["part"], p["word"]) for r in list(engine.run(text))[1:] for p in r["on"]}

    assert (20, 1111, 4) in on("She fell asleep on the") and (20, 1111, 4) in on(CAT)  # layer 19 works in round 20
    assert not any(part == 1111 for _, part, _ in on("It all depends on the"))
    assert (18, 3005, 5) in on("The flight from London to New")
    assert all(word >= 2 for _, _, word in on(CAT))


def test_only_parts_that_passed_a_test_are_in_the_dictionary():
    passed = [c for c in engine.DICTIONARY if c["test"] == "blind"]
    assert len(passed) == 65 and {(c["layer"], c["cell"]) for c in engine.DICTIONARY if c["test"] == "own"} == {(19, 1111), (16, 1411)}
    assert not any(c["layer"] == 23 and c["cell"] == 119 for c in engine.DICTIONARY)  # its description failed in 53
    late = {(c["layer"], c["cell"]): c["when"] for c in passed if c.get("from") == 57}
    assert len(late) == 30 and not {(23, 4729), (21, 2843), (20, 2276), (21, 1632), (20, 3427)} & set(late)  # passed once, not twice
    names = json.loads((Path(__file__).resolve().parent.parent / "experiments" / "57_cell_names.json").read_text(encoding="utf-8"))
    assert all(names[f"{n}/{c}"] == when for (n, c), when in late.items())  # the page shows exactly the tested words


def test_inside_view_has_every_word_and_stays_between_0_and_1():
    seen = look(FRANCE)
    assert len(seen["inside"]) == len(seen["stages"])
    assert all(len(row) == len(seen["words"]) and all(0 <= x <= 1 for x in row) for row in seen["inside"])


def test_inside_view_agrees_with_experiment_11():
    """The country matters early and not at the end; the last word the other way round."""
    seen = look(FRANCE)
    country, last = [w["text"] for w in seen["words"]].index(" France"), len(seen["words"]) - 1
    early, late = seen["inside"][seen["stages"].index(2)], seen["inside"][seen["stages"].index(22)]
    assert early[country] > 0.8 and late[country] < 0.05
    assert late[last] > 0.8


def test_swap_at_the_start_gives_the_other_answer_and_at_the_end_does_nothing():
    start, end = engine.swap(FRANCE, 4, "Germany", 0), engine.swap(FRANCE, 4, "Germany", STAGES - 1)
    assert start["after"][0] == start["other"][0]
    assert end["after"][0]["word"] == end["before"][0]["word"]
    assert (start["outcome"], end["outcome"]) == ("other", "same")
    assert start["other_prompt"] == "The capital city of Germany is called"


@pytest.mark.parametrize("call", [
    lambda: engine.run("   "),  # refused at once, not when the first round is asked for
    lambda: engine.run("word " * 500),
    lambda: engine.swap(FRANCE, 4, "", 6),
    lambda: engine.swap(FRANCE, 4, "Liechtenstein", 6),  # more than one piece
    lambda: engine.swap(FRANCE, 99, "Germany", 6),
    lambda: engine.swap(FRANCE, 4, "Germany", 99),
])
def test_impossible_requests_are_refused_with_a_reason(call):
    with pytest.raises(engine.Refused) as why:
        call()
    assert len(str(why.value)) > 10


def test_explanations_only_for_what_we_studied():
    assert look(FRANCE)["studied"]
    assert not look("The best way to learn something is")["studied"]
    assert not look("The capital city of banana is called")["studied"]


CAT = "The cat sat on the"


def test_small_parts_give_the_numbers_of_experiment_55():
    seen = engine.cells(CAT)
    mat = {name: next((w["chance"] for w in some if w["word"] == " mat"), 0) for name, some in seen["off"].items()}
    assert seen["answer"] == " mat" and seen["off"]["none"] == look(CAT)["next"]
    assert mat["none"] == pytest.approx(0.84, abs=0.02) and mat["sitting"] == pytest.approx(0.42, abs=0.03)
    assert mat["all"] == pytest.approx(0.03, abs=0.02) and mat["others"] > 0.5
    assert seen["back"] == {"30": 0.31, "1000": 0.62}


def test_small_parts_show_which_names_failed():
    """No cell passed both name tests in 55, and the page must not hide that."""
    some = engine.cells(CAT)["cells"]
    count = lambda part, what: sum(c[part] == what for c in some)
    assert len(some) == 30 and sum(c["sitting"] for c in some) == 3 and sum(c["checked"] for c in some) == 2
    assert (count("where_test", "held"), count("where_test", "not tested")) == (10, 4)
    assert (count("does_test", "held"), count("does_test", "not tested")) == (4, 19)
    assert not any(c["where_test"] == c["does_test"] == "held" for c in some)


def test_small_parts_only_for_the_sentence_we_studied():
    assert look(CAT)["cells"] and not look(FRANCE)["cells"] and not look("The dog sat on the")["cells"]
    with pytest.raises(engine.Refused):
        engine.cells("The dog sat on the")


def test_examples_on_the_page_work_and_can_be_changed():
    """Every example must be measurable, and its suggested word must fit in part 4."""
    page = (Path(engine.__file__).with_name("page.html")).read_text(encoding="utf-8")
    examples = json.loads("[" + page.split("const EXAMPLES = [")[1].split("];")[0] + "]")
    assert {CAT, FRANCE} <= {e[0] for e in examples} and examples[0][0] == CAT  # the page opens with the first
    for text, old, new in examples:
        words = [w["text"].strip() for w in look(text)["words"]]
        assert engine.swap(text, words.index(old), new, 0)["outcome"] == "other", text


@pytest.fixture(scope="module")
def address():
    server = make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def ask(address, path, body, **headers):
    request = urllib.request.Request(address + path, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_server_answers_and_refuses(address):
    assert urllib.request.urlopen(address + "/").status == 200
    with urllib.request.urlopen(urllib.request.Request(address + "/run", json.dumps({"prompt": FRANCE}).encode())) as reply:
        assert json.loads(reply.readline())["words"]  # the first line can be read before the rest is there
        assert len(reply.readlines()) == STAGES + 1
    status, reply = ask(address, "/run", {"prompt": ""})
    assert status == 400 and reply["error"]
    assert ask(address, "/run", {"prompt": 5})[0] == 400
    assert ask(address, "/cells", {"prompt": CAT})[0] == 200
    assert ask(address, "/cells", {"prompt": FRANCE})[0] == 400
    assert ask(address, "/nothing", {})[0] == 404


def test_server_listens_to_this_computer_unless_told_otherwise(monkeypatch):
    for value, expected in ((None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0")):
        monkeypatch.delenv("LISTEN", raising=False)
        if value:
            monkeypatch.setenv("LISTEN", value)
        server = make_server(0)
        assert server.server_address[0] == expected
        server.server_close()


def test_server_is_only_for_this_computer(address):
    assert address.startswith("http://127.0.0.1")
    assert ask(address, "/run", {"prompt": FRANCE}, Host="evil.example")[0] == 403
    assert ask(address, "/run", {"prompt": FRANCE}, Origin="http://evil.example")[0] == 403
