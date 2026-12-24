"""Shared tools: load the model, record the numbers inside it, and push them."""

import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

from which_model import MODEL

if not MODEL.is_dir():  # or transformers would go and look for it on the internet
    raise FileNotFoundError(f"There is no model in {MODEL}. See Setup in README.md.")

sys.stdout.reconfigure(encoding="utf-8")
logging.disable_progress_bar()
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
START = tokenizer.bos_token_id  # marks "a new text begins"
if START is None:  # Qwen names no start marker, but uses this one
    START = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if tokenizer.convert_ids_to_tokens(START) != "<|endoftext|>":
        raise ValueError("We do not know how this model marks the start of a text.")
if tokenizer.pad_token_id is None:  # filler, which the model never looks at
    tokenizer.pad_token = tokenizer.convert_ids_to_tokens(START)

# Some tokenizers put the start marker in front by themselves. Then "the first 12
# pieces" would be 11, and " Paris" would never be one piece. So we switch that off
# and remember it: LEAD is what this model expects in front of every text.
LEAD = []
if tokenizer("a").input_ids != tokenizer("a", add_special_tokens=False).input_ids:
    LEAD = [START] if tokenizer("a").input_ids[0] == START else []
    tokenizer.backend_tokenizer.post_processor = None
    if tokenizer("a").input_ids != tokenizer("a", add_special_tokens=False).input_ids:
        raise ValueError("This tokenizer keeps adding markers by itself.")


@torch.no_grad()
def record(texts, how="average", net=None):
    """What the model holds while reading each text: [text, stage, number].

    how="average": averaged over the tokens of the text. The start marker is
                   left out: it is the same for every text.
    how="last":    only the last token, which has seen the whole text.
    net:           use another model instead of the normal one.
    """
    net = net or model
    rows = [[START] + tokenizer(t).input_ids for t in texts]
    longest = max(map(len, rows))
    # Filler goes at the end, where it cannot affect the real tokens.
    ids = torch.tensor([r + [START] * (longest - len(r)) for r in rows], device=net.device)
    states = torch.stack(net.model(ids, output_hidden_states=True).hidden_states, 1)
    first = 1 if how == "average" else None
    picked = [states[i, :, (first or len(r) - 1) : len(r)].mean(1) for i, r in enumerate(rows)]
    return torch.stack(picked).to(device)


@torch.no_grad()
def record_stage(texts, stage, batch=32, equal=False):
    """Like record(), for many texts but only one stage: [text, number].

    Runs only the layers it needs. Texts of similar length go together.
    equal=True scales every token to the same size before averaging, so a few
    giant ones cannot drown the rest.
    """
    layers = model.model.layers
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    try:
        # One layer extra: the last stage gets rescaled, so ours must not be last.
        model.model.layers = layers[: stage + 1]
        for at in range(0, len(order), batch):
            part = order[at : at + batch]
            rows = [[START] + tokenizer(texts[i]).input_ids for i in part]
            longest = max(map(len, rows))
            ids = torch.tensor([r + [START] * (longest - len(r)) for r in rows], device=device)
            held = model.model(ids, output_hidden_states=True, use_cache=False).hidden_states[stage]
            for i, r, h in zip(part, rows, held):
                h = h[1 : len(r)]
                out[i] = (h / h.norm(dim=-1, keepdim=True) if equal else h).mean(0)
    finally:
        model.model.layers = layers
    return torch.stack(out)


# Small words that exist in only one of the two languages.
GERMAN = set("der das und ist nicht ein eine einen einem einer ich er sie wir mit auf für von zu im den dem "
             "sich auch aber wie es haben wurde sind mein meine ihre seine wenn dass bei oder nach".split())
ENGLISH = set("the a and is not of to with for from i you he she we it that this have had are my his her at on by "
              "as be or if when there your our their were".split())


def language(text):
    words = re.findall(r"\w+", text.lower())
    g, e = sum(w in GERMAN for w in words), sum(w in ENGLISH for w in words)
    return "German" if g > e else "English" if e > g else "unclear"


@torch.no_grad()
def write(openings, stage, pushes, new_tokens=24):
    """Continue each opening while adding its own push at one stage."""
    texts = []
    for i in range(0, len(openings), 60):
        batch = tokenizer(openings[i : i + 60], return_tensors="pt", padding=True, padding_side="left").to(device)
        push = pushes[i : i + 60, None]

        def hook(_module, _inputs, output):
            return (output[0] + push, *output[1:]) if isinstance(output, tuple) else output + push

        # Stage n is what comes out of layer n, and layers are counted from 0 here.
        handle = model.model.layers[stage - 1].register_forward_hook(hook)
        try:
            out = model.generate(**batch, max_new_tokens=new_tokens, do_sample=False, pad_token_id=START)
        finally:
            handle.remove()
        texts += tokenizer.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
    return texts


layers = model.model.layers
STAGES = len(layers)  # stage n = what goes into layer n+1, so 0 is the plain input


@torch.no_grad()
def read(ids):
    """What the model holds: [sentence, stage, token, number], and its chances (as logs)."""
    out = model(ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    return torch.stack(out.hidden_states[:STAGES], 1), out.logits[:, -1].log_softmax(-1)


@torch.no_grad()
def carry_on(held, stage):
    """Continue the calculation from what is held at a stage: [sentence, token, number] -> chances."""
    model.model.layers = layers[stage:]
    try:
        return model(inputs_embeds=held, use_cache=False, logits_to_keep=1).logits[:, -1].log_softmax(-1)
    finally:
        model.model.layers = layers


def swapped(held, stage, replacement, positions):
    """The chances after replacing the tokens at these positions, at one stage."""
    new = held[:, stage].clone()
    new[:, positions] = replacement[:, positions]
    return carry_on(new, stage)


@torch.no_grad()
def hold_word(held, position, given, first=0):
    """The chances when the word at this position holds given[:, n] at every stage n from `first` on.

    It is put back again before every layer, so the word itself cannot develop any
    other way. The words after it are calculated again and see it like this.
    given: [sentence, stage, number].
    """
    def put(n):
        def hook(_module, args):
            new = args[0].clone()
            new[:, position] = given[:, n]
            return (new, *args[1:])
        return hook

    handles = [layers[n].register_forward_pre_hook(put(n)) for n in range(first, STAGES)]
    try:
        return carry_on(held[:, first], first)
    finally:
        for h in handles:
            h.remove()
