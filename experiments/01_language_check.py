"""How well does the model know each language?

The same 20 sentences in six languages. For each sentence we ask: how surprised
was the model, in bits? Low surprise = it could predict the text well.

We compare the total for the WHOLE sentence, not the average per token, because
languages are cut into different numbers of tokens. The meaning is the same, so
the whole sentence is the fairer unit. It is still a rough comparison: some
languages simply need more words, and the translations are Claude's own.

Control: the same words in random order. If the model knows how the language
fits together, scrambled sentences must surprise it more.

Run from the project folder:
    .venv/Scripts/python.exe experiments/01_language_check.py
"""

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-0.5B"
SHUFFLES = 5

# One line per sentence, same order in every language.
# Chinese is written with spaces between words only so we can scramble it;
# the spaces are removed before the model sees it.
SENTENCES = {
    "English": """The cat is sleeping on the sofa.
My brother works in a hospital.
It has been raining since this morning.
We are going to the beach tomorrow.
The train arrives at eight o'clock.
She bought a new book yesterday.
The children are playing in the garden.
I would like a cup of coffee, please.
The house is old but very beautiful.
He forgot his keys at the office.
Water boils at one hundred degrees.
The sun rises in the east.
My grandmother tells good stories.
This restaurant is too expensive for us.
They have lived in this city for ten years.
The dog is afraid of the thunder.
I do not understand the question.
The shop is closed on Sunday.
We need more time to finish the work.
The winter was long and cold.""",
    "German": """Die Katze schläft auf dem Sofa.
Mein Bruder arbeitet in einem Krankenhaus.
Es regnet seit heute Morgen.
Wir gehen morgen an den Strand.
Der Zug kommt um acht Uhr an.
Sie hat gestern ein neues Buch gekauft.
Die Kinder spielen im Garten.
Ich hätte gern eine Tasse Kaffee, bitte.
Das Haus ist alt, aber sehr schön.
Er hat seine Schlüssel im Büro vergessen.
Wasser kocht bei hundert Grad.
Die Sonne geht im Osten auf.
Meine Großmutter erzählt gute Geschichten.
Dieses Restaurant ist zu teuer für uns.
Sie leben seit zehn Jahren in dieser Stadt.
Der Hund hat Angst vor dem Donner.
Ich verstehe die Frage nicht.
Das Geschäft ist am Sonntag geschlossen.
Wir brauchen mehr Zeit, um die Arbeit zu beenden.
Der Winter war lang und kalt.""",
    "French": """Le chat dort sur le canapé.
Mon frère travaille dans un hôpital.
Il pleut depuis ce matin.
Nous allons à la plage demain.
Le train arrive à huit heures.
Elle a acheté un nouveau livre hier.
Les enfants jouent dans le jardin.
Je voudrais une tasse de café, s'il vous plaît.
La maison est vieille mais très belle.
Il a oublié ses clés au bureau.
L'eau bout à cent degrés.
Le soleil se lève à l'est.
Ma grand-mère raconte de bonnes histoires.
Ce restaurant est trop cher pour nous.
Ils vivent dans cette ville depuis dix ans.
Le chien a peur du tonnerre.
Je ne comprends pas la question.
Le magasin est fermé le dimanche.
Nous avons besoin de plus de temps pour finir le travail.
L'hiver a été long et froid.""",
    "Spanish": """El gato duerme en el sofá.
Mi hermano trabaja en un hospital.
Llueve desde esta mañana.
Vamos a la playa mañana.
El tren llega a las ocho.
Ella compró un libro nuevo ayer.
Los niños juegan en el jardín.
Quisiera una taza de café, por favor.
La casa es vieja pero muy bonita.
Él olvidó sus llaves en la oficina.
El agua hierve a cien grados.
El sol sale por el este.
Mi abuela cuenta buenas historias.
Este restaurante es demasiado caro para nosotros.
Viven en esta ciudad desde hace diez años.
El perro tiene miedo de los truenos.
No entiendo la pregunta.
La tienda está cerrada los domingos.
Necesitamos más tiempo para terminar el trabajo.
El invierno fue largo y frío.""",
    "Danish": """Katten sover på sofaen.
Min bror arbejder på et hospital.
Det har regnet siden i morges.
Vi tager til stranden i morgen.
Toget ankommer klokken otte.
Hun købte en ny bog i går.
Børnene leger i haven.
Jeg vil gerne have en kop kaffe, tak.
Huset er gammelt, men meget smukt.
Han glemte sine nøgler på kontoret.
Vand koger ved hundrede grader.
Solen står op i øst.
Min bedstemor fortæller gode historier.
Denne restaurant er for dyr for os.
De har boet i denne by i ti år.
Hunden er bange for torden.
Jeg forstår ikke spørgsmålet.
Butikken er lukket om søndagen.
Vi har brug for mere tid til at afslutte arbejdet.
Vinteren var lang og kold.""",
    "Chinese": """猫 在 沙发 上 睡觉。
我 哥哥 在 医院 工作。
从 今天 早上 开始 一直 在 下雨。
我们 明天 去 海滩。
火车 八点 到达。
她 昨天 买了 一本 新 书。
孩子们 在 花园 里 玩。
请 给 我 一杯 咖啡。
这 房子 很 旧 但是 非常 漂亮。
他 把 钥匙 忘 在 办公室 了。
水 在 一百 度 时 沸腾。
太阳 从 东方 升起。
我 奶奶 很 会 讲 故事。
这家 餐厅 对 我们 来说 太 贵 了。
他们 在 这座 城市 住了 十年 了。
狗 害怕 打雷。
我 不 明白 这个 问题。
商店 星期天 不 营业。
我们 需要 更多 时间 来 完成 工作。
冬天 又 长 又 冷。""",
}

# Beginnings for the model to continue, so a human can judge the writing.
OPENINGS = {
    "English": ["Last summer my family and I travelled to"],
    "German": [
        "Letzten Sommer bin ich mit meiner Familie nach",
        "Mein Großvater war ein Mann, der",
        "Die Hauptstadt von Deutschland ist",
    ],
    "French": ["L'été dernier, ma famille et moi sommes allés à"],
    "Spanish": ["El verano pasado, mi familia y yo viajamos a"],
    "Danish": ["Sidste sommer rejste min familie og jeg til"],
    "Chinese": ["去年夏天，我和家人去了"],
}

sys.stdout.reconfigure(encoding="utf-8")
logging.disable_progress_bar()
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
START = tokenizer.convert_tokens_to_ids("<|endoftext|>")  # marks "a new text begins"


@torch.no_grad()
def surprise(texts):
    """For each text: total surprise in bits, and its number of tokens.

    Texts are run side by side for speed. Shorter ones are filled up at the end,
    which is safe: the model only looks backwards, so filler cannot affect them.
    """
    rows = [[START] + tokenizer(t).input_ids for t in texts]
    longest = max(map(len, rows))
    ids = torch.tensor([r + [START] * (longest - len(r)) for r in rows], device=device)
    logp = model(ids).logits[:, :-1].log_softmax(-1)
    picked = logp.gather(2, ids[:, 1:, None])[..., 0]
    return [(-picked[i, : len(r) - 1].sum().item() / math.log(2), len(r) - 1) for i, r in enumerate(rows)]


def scramble(words, rng):
    """Same words, different order. The final full stop stays at the end."""
    end = words[-1][-1]
    words = words[:-1] + [words[-1][:-1]]
    mixed = words[:]
    while mixed == words:
        rng.shuffle(mixed)
    mixed[-1] += end
    return mixed


rng = random.Random(0)
real, mixed, tokens = {}, {}, {}
for lang, block in SENTENCES.items():
    join = "" if lang == "Chinese" else " "
    rows = [line.split() for line in block.splitlines()]
    assert len(rows) == 20, (lang, len(rows))
    scored = surprise([join.join(r) for r in rows])
    real[lang] = np.array([s for s, _ in scored])
    tokens[lang] = np.array([t for _, t in scored])
    mixed[lang] = np.array(
        [np.mean([b for b, _ in surprise([join.join(scramble(r, rng)) for _ in range(SHUFFLES)])]) for r in rows]
    )

# Redraw the 20 sentences many times to see how much the average depends on them.
draw = np.random.default_rng(0).integers(0, 20, (5000, 20))

print("Surprise per sentence in bits (lower = the model knows it better)\n")
print(f"{'':9}{'tokens':>7}{'bits':>7}{'vs English':>12}{'(95% range)':>15}{'scrambled':>11}{'real wins':>11}")
for lang in SENTENCES:
    ratio = real[lang].mean() / real["English"].mean()
    boot = real[lang][draw].mean(1) / real["English"][draw].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((real[lang] < mixed[lang]).sum())
    print(
        f"{lang:9}{tokens[lang].mean():7.1f}{real[lang].mean():7.1f}{ratio:11.2f}x"
        f"{f'{lo:.2f}-{hi:.2f}':>15}{mixed[lang].mean() / real[lang].mean():10.2f}x{f'{wins}/20':>11}"
    )

print("\nWhat the model writes (always taking its top guess):")
for lang, openings in OPENINGS.items():
    for text in openings:
        ids = tokenizer(text, return_tensors="pt").to(device)
        out = model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=START)
        new = tokenizer.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"\n[{lang}] {text} >>>{new}")
