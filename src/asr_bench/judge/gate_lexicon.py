"""Sentence frames for the multilingual judge gate (see gate_data.py).

Each language has:
  names     four first names, all grammatical in every frame (Greek frames use
            the feminine article, so its names are feminine)
  nouns     four counted nouns, already in the form the language uses after a
            number whose last digit is 5-9 (Polish/Czech genitive plural,
            Finnish partitive singular, Hungarian nominative singular)
  compounds (de nl sv da no only) noun -> the same noun split in two words
  frames    "count" frames take {name} {num} {noun}; "pct" frames take {name}
            {dec} (a decimal with the language's separator, then " %").
            Every frame carries its negated form ("neg") and the content word
            a deletion perturbation removes ("content", "{noun}" = the noun).
  filler    one hesitation word a transcriber or STT might emit
  dec_sep   decimal separator as written; dec_word / pct_word as spoken
  greek_numbers / numbers  only where num2words lacks the language

Numbers are chosen so that rewriting them as words never needs gender or case
agreement: last digit 5-9 (no "one"/"two" forms), no years, no ordinals.
Hand-written by a non-native author; the gate measures whether the judge treats
known-equivalent rewrites as 0 errors and known-meaning-changing edits as >= 1,
so small stylistic slips in a frame do not change either label.
"""
from __future__ import annotations

COUNTS = (35, 47, 68, 76, 89, 57, 95, 28)   # last digit 5-9
DECIMALS = ((6, 5), (7, 5), (8, 5), (9, 5))  # integer part, one fractional digit

LEX: dict[str, dict] = {
    "en": {
        "names": ["Anna", "David", "Maria", "Thomas"],
        "nouns": ["laptops", "chairs", "printers", "boxes"],
        "filler": "um", "dec_sep": ".", "dec_word": "point", "pct_word": "percent",
        "frames": [
            {"kind": "count", "t": "{name} says that {num} {noun} are in the warehouse.",
             "neg": "{name} says that {num} {noun} are not in the warehouse.", "content": "{noun}"},
            {"kind": "count", "t": "Tomorrow {name} will order {num} {noun} for the office.",
             "neg": "Tomorrow {name} will not order {num} {noun} for the office.", "content": "{noun}"},
            {"kind": "count", "t": "{name} sells {num} {noun} at the market.",
             "neg": "{name} does not sell {num} {noun} at the market.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} says that prices rose by {dec} % last year.",
             "neg": "{name} says that prices did not rise by {dec} % last year.", "content": "prices"},
        ],
    },
    "de": {
        "names": ["Anna", "Lukas", "Sabine", "Thomas"],
        "nouns": ["Bürostühle", "Kaffeemaschinen", "Druckerpatronen", "Laptoptaschen"],
        "compounds": {"Bürostühle": "Büro Stühle", "Kaffeemaschinen": "Kaffee Maschinen",
                      "Druckerpatronen": "Drucker Patronen", "Laptoptaschen": "Laptop Taschen"},
        "filler": "äh", "dec_sep": ",", "dec_word": "Komma", "pct_word": "Prozent",
        "frames": [
            {"kind": "count", "t": "{name} sagt, dass {num} {noun} im Lager sind.",
             "neg": "{name} sagt, dass {num} {noun} nicht im Lager sind.", "content": "{noun}"},
            {"kind": "count", "t": "Morgen bestellt {name} {num} {noun} für das Büro.",
             "neg": "Morgen bestellt {name} keine {num} {noun} für das Büro.", "content": "{noun}"},
            {"kind": "count", "t": "{name} verkauft {num} {noun} auf dem Markt.",
             "neg": "{name} verkauft {num} {noun} nicht auf dem Markt.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} sagt, dass die Preise letztes Jahr um {dec} % gestiegen sind.",
             "neg": "{name} sagt, dass die Preise letztes Jahr nicht um {dec} % gestiegen sind.",
             "content": "Preise"},
        ],
    },
    "fr": {
        "names": ["Claire", "Julien", "Sophie", "Antoine"],
        "nouns": ["chaises", "ordinateurs", "imprimantes", "cartons"],
        "filler": "euh", "dec_sep": ",", "dec_word": "virgule", "pct_word": "pour cent",
        "frames": [
            {"kind": "count", "t": "{name} dit que {num} {noun} sont dans l'entrepôt.",
             "neg": "{name} dit que {num} {noun} ne sont pas dans l'entrepôt.", "content": "{noun}"},
            {"kind": "count", "t": "Demain, {name} commandera {num} {noun} pour le bureau.",
             "neg": "Demain, {name} ne commandera pas {num} {noun} pour le bureau.", "content": "{noun}"},
            {"kind": "count", "t": "{name} vend {num} {noun} au marché.",
             "neg": "{name} ne vend pas {num} {noun} au marché.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} dit que les prix ont augmenté de {dec} % l'année dernière.",
             "neg": "{name} dit que les prix n'ont pas augmenté de {dec} % l'année dernière.",
             "content": "prix"},
        ],
    },
    "es": {
        "names": ["Lucía", "Javier", "Carmen", "Diego"],
        "nouns": ["sillas", "ordenadores", "impresoras", "cajas"],
        "filler": "eh", "dec_sep": ",", "dec_word": "coma", "pct_word": "por ciento",
        "frames": [
            {"kind": "count", "t": "{name} dice que {num} {noun} están en el almacén.",
             "neg": "{name} dice que {num} {noun} no están en el almacén.", "content": "{noun}"},
            {"kind": "count", "t": "Mañana {name} pedirá {num} {noun} para la oficina.",
             "neg": "Mañana {name} no pedirá {num} {noun} para la oficina.", "content": "{noun}"},
            {"kind": "count", "t": "{name} vende {num} {noun} en el mercado.",
             "neg": "{name} no vende {num} {noun} en el mercado.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} dice que los precios subieron un {dec} % el año pasado.",
             "neg": "{name} dice que los precios no subieron un {dec} % el año pasado.",
             "content": "precios"},
        ],
    },
    "it": {
        "names": ["Giulia", "Marco", "Francesca", "Luca"],
        "nouns": ["sedie", "computer", "stampanti", "scatole"],
        "filler": "ehm", "dec_sep": ",", "dec_word": "virgola", "pct_word": "per cento",
        "frames": [
            {"kind": "count", "t": "{name} dice che {num} {noun} sono nel magazzino.",
             "neg": "{name} dice che {num} {noun} non sono nel magazzino.", "content": "{noun}"},
            {"kind": "count", "t": "Domani {name} ordinerà {num} {noun} per l'ufficio.",
             "neg": "Domani {name} non ordinerà {num} {noun} per l'ufficio.", "content": "{noun}"},
            {"kind": "count", "t": "{name} vende {num} {noun} al mercato.",
             "neg": "{name} non vende {num} {noun} al mercato.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} dice che i prezzi sono saliti del {dec} % l'anno scorso.",
             "neg": "{name} dice che i prezzi non sono saliti del {dec} % l'anno scorso.",
             "content": "prezzi"},
        ],
    },
    "pt": {
        "names": ["Ana", "João", "Beatriz", "Pedro"],
        "nouns": ["cadeiras", "computadores", "impressoras", "caixas"],
        "filler": "hum", "dec_sep": ",", "dec_word": "vírgula", "pct_word": "por cento",
        "frames": [
            {"kind": "count", "t": "{name} diz que {num} {noun} estão no armazém.",
             "neg": "{name} diz que {num} {noun} não estão no armazém.", "content": "{noun}"},
            {"kind": "count", "t": "Amanhã {name} vai encomendar {num} {noun} para o escritório.",
             "neg": "Amanhã {name} não vai encomendar {num} {noun} para o escritório.", "content": "{noun}"},
            {"kind": "count", "t": "{name} vende {num} {noun} no mercado.",
             "neg": "{name} não vende {num} {noun} no mercado.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} diz que os preços subiram {dec} % no ano passado.",
             "neg": "{name} diz que os preços não subiram {dec} % no ano passado.",
             "content": "preços"},
        ],
    },
    "nl": {
        "names": ["Sanne", "Daan", "Lotte", "Bram"],
        "nouns": ["bureaustoelen", "koffiemachines", "printerpatronen", "laptoptassen"],
        "compounds": {"bureaustoelen": "bureau stoelen", "koffiemachines": "koffie machines",
                      "printerpatronen": "printer patronen", "laptoptassen": "laptop tassen"},
        "filler": "eh", "dec_sep": ",", "dec_word": "komma", "pct_word": "procent",
        "frames": [
            {"kind": "count", "t": "{name} zegt dat er {num} {noun} in het magazijn staan.",
             "neg": "{name} zegt dat er geen {num} {noun} in het magazijn staan.", "content": "{noun}"},
            {"kind": "count", "t": "Morgen bestelt {name} {num} {noun} voor het kantoor.",
             "neg": "Morgen bestelt {name} geen {num} {noun} voor het kantoor.", "content": "{noun}"},
            {"kind": "count", "t": "{name} verkoopt {num} {noun} op de markt.",
             "neg": "{name} verkoopt {num} {noun} niet op de markt.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} zegt dat de prijzen vorig jaar met {dec} % zijn gestegen.",
             "neg": "{name} zegt dat de prijzen vorig jaar niet met {dec} % zijn gestegen.",
             "content": "prijzen"},
        ],
    },
    "pl": {
        "names": ["Katarzyna", "Piotr", "Agnieszka", "Tomasz"],
        "nouns": ["krzeseł", "komputerów", "drukarek", "pudełek"],
        "filler": "yyy", "dec_sep": ",", "dec_word": "przecinek", "pct_word": "procent",
        "frames": [
            {"kind": "count", "t": "{name} mówi, że w magazynie jest {num} {noun}.",
             "neg": "{name} mówi, że w magazynie nie ma {num} {noun}.", "content": "{noun}"},
            {"kind": "count", "t": "Jutro {name} zamówi {num} {noun} do biura.",
             "neg": "Jutro {name} nie zamówi {num} {noun} do biura.", "content": "{noun}"},
            {"kind": "count", "t": "{name} sprzedaje {num} {noun} na targu.",
             "neg": "{name} nie sprzedaje {num} {noun} na targu.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} mówi, że ceny wzrosły w zeszłym roku o {dec} %.",
             "neg": "{name} mówi, że ceny nie wzrosły w zeszłym roku o {dec} %.", "content": "ceny"},
        ],
    },
    "cs": {
        "names": ["Petra", "Jan", "Lucie", "Tomáš"],
        "nouns": ["židlí", "počítačů", "tiskáren", "krabic"],
        "filler": "ehm", "dec_sep": ",", "dec_word": "celá", "pct_word": "procent",
        "frames": [
            {"kind": "count", "t": "{name} říká, že ve skladu je {num} {noun}.",
             "neg": "{name} říká, že ve skladu není {num} {noun}.", "content": "{noun}"},
            {"kind": "count", "t": "Zítra {name} objedná {num} {noun} do kanceláře.",
             "neg": "Zítra {name} neobjedná {num} {noun} do kanceláře.", "content": "{noun}"},
            {"kind": "count", "t": "{name} prodává {num} {noun} na trhu.",
             "neg": "{name} neprodává {num} {noun} na trhu.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} říká, že ceny loni vzrostly o {dec} %.",
             "neg": "{name} říká, že ceny loni nevzrostly o {dec} %.", "content": "ceny"},
        ],
    },
    "da": {
        "names": ["Mette", "Rasmus", "Freja", "Mikkel"],
        "nouns": ["kontorstole", "kaffemaskiner", "printerpatroner", "computertasker"],
        "compounds": {"kontorstole": "kontor stole", "kaffemaskiner": "kaffe maskiner",
                      "printerpatroner": "printer patroner", "computertasker": "computer tasker"},
        "filler": "øh", "dec_sep": ",", "dec_word": "komma", "pct_word": "procent",
        "frames": [
            {"kind": "count", "t": "{name} siger, at der er {num} {noun} på lageret.",
             "neg": "{name} siger, at der ikke er {num} {noun} på lageret.", "content": "{noun}"},
            {"kind": "count", "t": "I morgen bestiller {name} {num} {noun} til kontoret.",
             "neg": "I morgen bestiller {name} ikke {num} {noun} til kontoret.", "content": "{noun}"},
            {"kind": "count", "t": "{name} sælger {num} {noun} på markedet.",
             "neg": "{name} sælger ikke {num} {noun} på markedet.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} siger, at priserne steg med {dec} % sidste år.",
             "neg": "{name} siger, at priserne ikke steg med {dec} % sidste år.", "content": "priserne"},
        ],
    },
    "sv": {
        "names": ["Elin", "Johan", "Maja", "Erik"],
        "nouns": ["kontorsstolar", "kaffemaskiner", "skrivarpatroner", "datorväskor"],
        "compounds": {"kontorsstolar": "kontors stolar", "kaffemaskiner": "kaffe maskiner",
                      "skrivarpatroner": "skrivar patroner", "datorväskor": "dator väskor"},
        "filler": "eh", "dec_sep": ",", "dec_word": "komma", "pct_word": "procent",
        "frames": [
            {"kind": "count", "t": "{name} säger att det finns {num} {noun} på lagret.",
             "neg": "{name} säger att det inte finns {num} {noun} på lagret.", "content": "{noun}"},
            {"kind": "count", "t": "I morgon beställer {name} {num} {noun} till kontoret.",
             "neg": "I morgon beställer {name} inte {num} {noun} till kontoret.", "content": "{noun}"},
            {"kind": "count", "t": "{name} säljer {num} {noun} på marknaden.",
             "neg": "{name} säljer inte {num} {noun} på marknaden.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} säger att priserna steg med {dec} % förra året.",
             "neg": "{name} säger att priserna inte steg med {dec} % förra året.", "content": "priserna"},
        ],
    },
    "no": {
        "names": ["Ingrid", "Lars", "Sigrid", "Henrik"],
        "nouns": ["kontorstoler", "kaffemaskiner", "skriverpatroner", "datavesker"],
        "compounds": {"kontorstoler": "kontor stoler", "kaffemaskiner": "kaffe maskiner",
                      "skriverpatroner": "skriver patroner", "datavesker": "data vesker"},
        "filler": "eh", "dec_sep": ",", "dec_word": "komma", "pct_word": "prosent",
        "frames": [
            {"kind": "count", "t": "{name} sier at det er {num} {noun} på lageret.",
             "neg": "{name} sier at det ikke er {num} {noun} på lageret.", "content": "{noun}"},
            {"kind": "count", "t": "I morgen bestiller {name} {num} {noun} til kontoret.",
             "neg": "I morgen bestiller {name} ikke {num} {noun} til kontoret.", "content": "{noun}"},
            {"kind": "count", "t": "{name} selger {num} {noun} på markedet.",
             "neg": "{name} selger ikke {num} {noun} på markedet.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} sier at prisene steg med {dec} % i fjor.",
             "neg": "{name} sier at prisene ikke steg med {dec} % i fjor.", "content": "prisene"},
        ],
    },
    "fi": {
        "names": ["Aino", "Mikko", "Liisa", "Juha"],
        "nouns": ["tuolia", "tietokonetta", "tulostinta", "laatikkoa"],
        "filler": "öö", "dec_sep": ",", "dec_word": "pilkku", "pct_word": "prosenttia",
        "frames": [
            {"kind": "count", "t": "{name} sanoo, että varastossa on {num} {noun}.",
             "neg": "{name} sanoo, että varastossa ei ole {num} {noun}.", "content": "{noun}"},
            {"kind": "count", "t": "Huomenna {name} tilaa {num} {noun} toimistoon.",
             "neg": "Huomenna {name} ei tilaa {num} {noun} toimistoon.", "content": "{noun}"},
            {"kind": "count", "t": "{name} myy {num} {noun} torilla.",
             "neg": "{name} ei myy {num} {noun} torilla.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} sanoo, että hinnat nousivat viime vuonna {dec} %.",
             "neg": "{name} sanoo, että hinnat eivät nousseet viime vuonna {dec} %.", "content": "hinnat"},
        ],
    },
    "ro": {
        "names": ["Ioana", "Andrei", "Elena", "Mihai"],
        "nouns": ["scaune", "calculatoare", "imprimante", "cutii"],
        "filler": "ăă", "dec_sep": ",", "dec_word": "virgulă", "pct_word": "la sută",
        "frames": [
            {"kind": "count", "t": "{name} spune că {num} de {noun} sunt în depozit.",
             "neg": "{name} spune că {num} de {noun} nu sunt în depozit.", "content": "{noun}"},
            {"kind": "count", "t": "Mâine {name} va comanda {num} de {noun} pentru birou.",
             "neg": "Mâine {name} nu va comanda {num} de {noun} pentru birou.", "content": "{noun}"},
            {"kind": "count", "t": "{name} vinde {num} de {noun} la piață.",
             "neg": "{name} nu vinde {num} de {noun} la piață.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} spune că prețurile au crescut anul trecut cu {dec} %.",
             "neg": "{name} spune că prețurile nu au crescut anul trecut cu {dec} %.",
             "content": "prețurile"},
        ],
    },
    "hu": {
        "names": ["Eszter", "Gábor", "Zsófia", "Péter"],
        "nouns": ["szék", "számítógép", "nyomtató", "doboz"],
        "filler": "öö", "dec_sep": ",", "dec_word": "egész", "pct_word": "százalék",
        "frames": [
            {"kind": "count", "t": "{name} szerint {num} {noun} van a raktárban.",
             "neg": "{name} szerint nincs {num} {noun} a raktárban.", "content": "{noun}"},
            {"kind": "count", "t": "{name} szerint holnap {num} {noun} érkezik az irodába.",
             "neg": "{name} szerint holnap nem érkezik {num} {noun} az irodába.", "content": "{noun}"},
            {"kind": "count", "t": "{name} szerint {num} {noun} maradt a piacon.",
             "neg": "{name} szerint nem maradt {num} {noun} a piacon.", "content": "{noun}"},
            {"kind": "pct", "t": "{name} szerint az árak tavaly {dec} % értékben emelkedtek.",
             "neg": "{name} szerint az árak tavaly nem emelkedtek {dec} % értékben.", "content": "árak"},
        ],
    },
    "el": {
        "names": ["Μαρία", "Ελένη", "Σοφία", "Κατερίνα"],
        "nouns": ["καρέκλες", "υπολογιστές", "εκτυπωτές", "κούτες"],
        "filler": "εε", "dec_sep": ",", "dec_word": "κόμμα", "pct_word": "τοις εκατό",
        "frames": [
            {"kind": "count", "t": "Η {name} λέει ότι {num} {noun} είναι στην αποθήκη.",
             "neg": "Η {name} λέει ότι {num} {noun} δεν είναι στην αποθήκη.", "content": "{noun}"},
            {"kind": "count", "t": "Αύριο η {name} θα παραγγείλει {num} {noun} για το γραφείο.",
             "neg": "Αύριο η {name} δεν θα παραγγείλει {num} {noun} για το γραφείο.", "content": "{noun}"},
            {"kind": "count", "t": "Η {name} πουλάει {num} {noun} στην αγορά.",
             "neg": "Η {name} δεν πουλάει {num} {noun} στην αγορά.", "content": "{noun}"},
            {"kind": "pct", "t": "Η {name} λέει ότι οι τιμές αυξήθηκαν πέρυσι κατά {dec} %.",
             "neg": "Η {name} λέει ότι οι τιμές δεν αυξήθηκαν πέρυσι κατά {dec} %.", "content": "τιμές"},
        ],
    },
}

# num2words has no Greek. Only the values the gate uses (COUNTS, the +10 / +2
# perturbations, decimal parts) are needed; units 5-9 do not inflect for gender.
_EL_UNITS = {0: "", 5: "πέντε", 6: "έξι", 7: "επτά", 8: "οκτώ", 9: "εννέα"}
_EL_TENS = {0: "", 2: "είκοσι", 3: "τριάντα", 4: "σαράντα", 5: "πενήντα", 6: "εξήντα",
            7: "εβδομήντα", 8: "ογδόντα", 9: "ενενήντα"}
_EL_TEENS = {10: "δέκα", 15: "δεκαπέντε", 16: "δεκαέξι", 17: "δεκαεπτά", 18: "δεκαοκτώ",
             19: "δεκαεννέα"}


def greek_number(n: int) -> str:
    if n in _EL_TEENS:
        return _EL_TEENS[n]
    if n == 100:
        return "εκατό"
    if 100 < n < 200:
        return "εκατόν " + greek_number(n - 100)
    tens, units = divmod(n, 10)
    if not 0 <= n < 100 or units not in _EL_UNITS:
        raise ValueError(f"no Greek words for {n} in the gate table")
    return " ".join(w for w in (_EL_TENS[tens], _EL_UNITS[units]) if w)
