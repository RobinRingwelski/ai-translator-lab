"""The sentences we use, in one place."""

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

# New German/English pairs, never used to FIND anything. Only for testing.
NEW_ENGLISH = """My neighbour repairs old bicycles.
The soup needs a little more salt.
Can you tell me where the station is?
The bridge was built in the last century.
Nobody knew the answer.
I have been learning to play the piano for two years.
The doctor says that I should sleep more.
If it snows, the school stays closed.
Her car is faster than mine.
The birds fly south in autumn.
Please open the window.
The government wants to lower taxes.
He lost the game but he was not sad.
There are three apples on the table.
Our teacher speaks very quietly.
The letter was sent to the wrong address.
Why did you not call me?
The mountain is higher than the clouds.
They sold their company for a lot of money.
Tonight we are cooking fish with potatoes.""".splitlines()

NEW_GERMAN = """Mein Nachbar repariert alte Fahrräder.
Die Suppe braucht etwas mehr Salz.
Können Sie mir sagen, wo der Bahnhof ist?
Die Brücke wurde im letzten Jahrhundert gebaut.
Niemand wusste die Antwort.
Ich lerne seit zwei Jahren Klavier spielen.
Der Arzt sagt, dass ich mehr schlafen soll.
Wenn es schneit, bleibt die Schule geschlossen.
Ihr Auto ist schneller als meines.
Die Vögel fliegen im Herbst nach Süden.
Bitte öffne das Fenster.
Die Regierung will die Steuern senken.
Er hat das Spiel verloren, aber er war nicht traurig.
Auf dem Tisch liegen drei Äpfel.
Unser Lehrer spricht sehr leise.
Der Brief wurde an die falsche Adresse geschickt.
Warum hast du mich nicht angerufen?
Der Berg ist höher als die Wolken.
Sie haben ihre Firma für viel Geld verkauft.
Heute Abend kochen wir Fisch mit Kartoffeln.""".splitlines()


def plain(lang):
    """The sentences of one language, as normal text."""
    lines = SENTENCES[lang].splitlines()
    return [line.replace(" ", "") for line in lines] if lang == "Chinese" else lines


# Who does what to whom. Same words, swapped roles.
# English A, English B, then German as: "der A", "den A", "der B", "den B", verb.
ROLES = """dog|man|bites|der Hund|den Hund|der Mann|den Mann|beißt
doctor|teacher|calls|der Arzt|den Arzt|der Lehrer|den Lehrer|ruft
father|son|is looking for|der Vater|den Vater|der Sohn|den Sohn|sucht
king|thief|sees|der König|den König|der Dieb|den Dieb|sieht
brother|friend|visits|der Bruder|den Bruder|der Freund|den Freund|besucht
cook|waiter|asks|der Koch|den Koch|der Kellner|den Kellner|fragt
wolf|bear|hunts|der Wolf|den Wolf|der Bär|den Bären|jagt
boss|neighbour|knows|der Chef|den Chef|der Nachbar|den Nachbarn|kennt
driver|policeman|hears|der Fahrer|den Fahrer|der Polizist|den Polizisten|hört
boy|grandfather|loves|der Junge|den Jungen|der Großvater|den Großvater|liebt
painter|poet|praises|der Maler|den Maler|der Dichter|den Dichter|lobt
uncle|lawyer|pays|der Onkel|den Onkel|der Anwalt|den Anwalt|bezahlt
farmer|soldier|saves|der Bauer|den Bauern|der Soldat|den Soldaten|rettet
monkey|bird|watches|der Affe|den Affen|der Vogel|den Vogel|beobachtet
guest|owner|greets|der Gast|den Gast|der Besitzer|den Besitzer|begrüßt
donkey|fox|kicks|der Esel|den Esel|der Fuchs|den Fuchs|tritt"""


def roles():
    """Three lists of (A does it to B, B does it to A): English, German, and
    German with the object first, which flips the word order but not the meaning."""
    english, german, flipped = [], [], []
    for line in ROLES.splitlines():
        a, b, does, der_a, den_a, der_b, den_b, tut = line.split("|")
        cap = lambda x: x[0].upper() + x[1:]
        english.append((f"The {a} {does} the {b}.", f"The {b} {does} the {a}."))
        german.append((f"{cap(der_a)} {tut} {den_b}.", f"{cap(der_b)} {tut} {den_a}."))
        flipped.append((f"{cap(den_b)} {tut} {der_a}.", f"{cap(den_a)} {tut} {der_b}."))
    return english, german, flipped


# Topics. Eight English sentences each.
TOPICS = {
    "war": """The soldiers attacked the village at dawn.
The army lost many men in the battle.
Bombs fell on the city all night.
The general ordered his troops to retreat.
The enemy crossed the border with tanks.
Thousands were killed in the fighting.
The war lasted for six years.
The soldier carried his weapon through the mud.""",
    "food": """She baked fresh bread with butter.
We ate soup and cheese for lunch.
The cook fried the onions in a pan.
This cake tastes sweet and delicious.
He put the vegetables and meat on the plate.
Dinner was rice with chicken.
They ordered pizza and salad at the restaurant.
The recipe needs eggs, milk and sugar.""",
    "music": """The orchestra played a symphony.
She sings in a choir every week.
He plays the guitar in a band.
The concert began with a slow melody.
The pianist practised the piece for hours.
Everyone danced to the song.
The violin sounded sad and beautiful.
The singer recorded a new album.""",
    "sea": """The ship sailed across the ocean.
Waves crashed against the rocks.
The fishermen pulled their nets into the boat.
Dolphins swam next to the ship.
The captain saw an island on the horizon.
We walked along the beach to the harbour.
The water was deep, blue and salty.
The sailors feared the storm at sea.""",
}

# The same sentences in German.
TOPICS_GERMAN = {
    "war": """Die Soldaten griffen das Dorf im Morgengrauen an.
Die Armee verlor viele Männer in der Schlacht.
Die ganze Nacht fielen Bomben auf die Stadt.
Der General befahl seinen Truppen den Rückzug.
Der Feind überquerte die Grenze mit Panzern.
Tausende wurden bei den Kämpfen getötet.
Der Krieg dauerte sechs Jahre.
Der Soldat trug seine Waffe durch den Schlamm.""",
    "food": """Sie backte frisches Brot mit Butter.
Wir aßen Suppe und Käse zu Mittag.
Der Koch briet die Zwiebeln in einer Pfanne.
Dieser Kuchen schmeckt süß und lecker.
Er legte das Gemüse und das Fleisch auf den Teller.
Zum Abendessen gab es Reis mit Huhn.
Sie bestellten Pizza und Salat im Restaurant.
Für das Rezept braucht man Eier, Milch und Zucker.""",
    "music": """Das Orchester spielte eine Sinfonie.
Sie singt jede Woche in einem Chor.
Er spielt Gitarre in einer Band.
Das Konzert begann mit einer langsamen Melodie.
Der Pianist übte das Stück stundenlang.
Alle tanzten zu dem Lied.
Die Geige klang traurig und schön.
Der Sänger nahm ein neues Album auf.""",
    "sea": """Das Schiff segelte über den Ozean.
Wellen schlugen gegen die Felsen.
Die Fischer zogen ihre Netze ins Boot.
Delfine schwammen neben dem Schiff.
Der Kapitän sah eine Insel am Horizont.
Wir gingen am Strand entlang zum Hafen.
Das Wasser war tief, blau und salzig.
Die Seeleute fürchteten den Sturm auf dem Meer.""",
}

# New topic sentences, only for testing. The two languages are NOT translations.
NEW_TOPICS = {
    "war": """The troops defended the bridge against the invaders.
Many civilians fled from the bombing.
The commander planned a surprise attack.
Two armies fought for control of the valley.
The wounded soldiers were taken to a camp.
Rockets destroyed the military base.
After the defeat, the army surrendered.
The rebels fired at the tanks.""",
    "food": """My mother makes the best apple pie.
The fish was served with lemon and potatoes.
I put honey in my yoghurt every morning.
These tomatoes are ripe and juicy.
The baker sells rolls and cookies.
He grilled sausages for the guests.
The sauce needs more garlic and pepper.
For breakfast she had toast with jam.""",
    "music": """The drummer kept a steady rhythm.
Her voice filled the opera house.
The band wrote a new song about love.
He learned to play the trumpet at school.
The audience clapped after the last tune.
The composer finished his third symphony.
They sang old folk songs together.
The radio played jazz all evening.""",
    "sea": """A whale appeared behind the boat.
The tide was high and the wind was strong.
The sailor threw the anchor into the water.
Seagulls flew over the harbour.
The divers explored a coral reef.
The ferry takes two hours to reach the island.
Their yacht sank near the coast.
Shells and seaweed lay on the sand.""",
}
NEW_TOPICS_GERMAN = {
    "war": """Die Truppen marschierten in Richtung Front.
Der Angriff kam ohne Warnung.
Viele Familien flohen vor den Bomben.
Der Offizier gab den Befehl zu schießen.
Das Militär besetzte die Hauptstadt.
Die Verwundeten lagen auf dem Schlachtfeld.
Beide Länder unterschrieben einen Waffenstillstand.
Der Panzer zerstörte die Mauer.""",
    "food": """Zum Frühstück esse ich Brötchen mit Marmelade.
Die Nudeln sind noch nicht gar.
Meine Oma kocht die beste Kartoffelsuppe.
Der Salat braucht mehr Essig und Öl.
Wir grillen heute Würstchen.
Die Erdbeeren sind süß und reif.
Er schneidet den Schinken in dünne Scheiben.
Zum Nachtisch gibt es Eis mit Sahne.""",
    "music": """Der Schlagzeuger gab den Takt vor.
Ihre Stimme füllte das Opernhaus.
Die Sängerin bekam viel Applaus.
Mein Bruder lernt Trompete.
Der Komponist schrieb viele Lieder.
Im Radio lief den ganzen Abend Jazz.
Die Kinder sangen im Chor.
Der Dirigent hob den Taktstock.""",
    "sea": """Die Möwen kreisten über dem Hafen.
Bei Flut steht der Strand unter Wasser.
Der Matrose warf den Anker aus.
Die Fähre fährt jeden Tag zur Insel.
Ein Wal tauchte neben dem Boot auf.
Die Taucher sahen bunte Korallen.
Das Segelboot kenterte vor der Küste.
Im Sand lagen viele Muscheln.""",
}

# Pieces of German words that give the topic away.
GIVEAWAYS = {
    "war": "krieg soldat armee schlacht bombe feind truppe waffe kämpf angriff angegriffen general panzer getötet militär".split(),
    "food": "essen brot butter suppe käse kuchen fleisch gemüse koch reis huhn pizza salat rezept milch zucker lecker geschmack schmeck küche speise restaurant gegessen mahlzeit".split(),
    "music": "musik lied sing sang gitarre konzert melodie klavier tanz violine geige orchester chor band album spielte oper".split(),
    "sea": "meer schiff boot welle insel strand hafen fisch ozean see kapitän segel küste wasser matrose".split(),
}

GERMAN_OPENINGS = ["Der alte Mann erinnerte sich an", "Als ich jung war,", "Das Wichtigste an diesem Tag war", "Sie dachte lange über",
                   "Vor vielen Jahren gab es", "Mein Freund spricht immer von", "Im Fernsehen sahen wir", "Auf dem Bild sieht man",
                   "Der Lehrer erklärte den Kindern", "Plötzlich hörten wir"]


GIVEAWAYS_ENGLISH = {
    "war": "war battle soldier army troop bomb enemy weapon attack military tank killed fight general".split(),
    "food": "food eat ate bread butter soup cheese cake meat vegetable cook rice chicken pizza salad recipe milk sugar delicious meal lunch dinner breakfast bacon egg eggs sausage restaurant".split(),
    "music": "music song songs sing sang guitar concert melody piano dance violin orchestra choir band album singer".split(),
    "sea": "sea ship ships boat wave island beach harbour harbor fish ocean captain sail coast shore sailor".split(),
}
ENGLISH_OPENINGS = ["The old man sat down and", "My favourite food is", "After the war, the country",
                    "The problem with this idea is", "Yesterday I met a woman who", "A good friend is someone",
                    "The company announced that", "At night the forest", "Children need", "The book tells the story of"]


def about(text, topic, words_for=None):
    """Is this text about the topic? Whole words for short, risky pieces."""
    words_for = words_for or GIVEAWAYS
    words = "".join(c if c.isalpha() else " " for c in text.lower()).split()
    return any(w == g if len(g) <= 4 else g in w for w in words for g in words_for[topic])
