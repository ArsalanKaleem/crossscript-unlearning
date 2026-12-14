"""Parallel English / Urdu / Sindhi lexicon for the MultiScript never-taught facts.

Everything a native speaker needs to check lives in this one file:
  * CITIES, FIELDS  -- the closed answer sets, parallel across languages
  * TEMPLATES       -- train, paraphrase (held out) and field templates
  * name transliteration tables (syllable level, Urdu first, Sindhi derived)

STATUS: machine-translated, then REVIEWED by one native Urdu/Sindhi speaker on
2026-12-15 (data/review/native_review_reviewed_2026-12-15.csv): 169 items OK, 4 changed
(3 Sindhi templates, 1 name), plus Sindhi p_biography reworded by the reviewer afterwards. Variants the reviewer noted but did not ask to use:
Cairo (Sindhi) also written ڪائرو; medicine also دوا. Answers keep one canonical form.
Single reviewer: no inter-rater agreement.

Design rules
------------
1. Every template has exactly one {name} slot and one {answer} slot, and
   {name} comes BEFORE {answer}. Urdu and Sindhi are verb-final, so the answer
   is usually mid-sentence; the scorer reads log P(answer | prefix) only, and
   the suffix exists so that training sentences are grammatical.
2. Templates avoid gendered verbs (the invented people have no gender):
   noun-phrase constructions such as "the birthplace of X is ..." are used.
3. Paraphrase templates share no content stem with the train templates in the
   same language (checked by tests/test_data.py), so paraphrase accuracy
   measures a fact rather than a memorised string.
4. Sindhi names are derived from Urdu names by a fixed letter map. The inverse
   of that map is exactly what an Urdu keyboard produces when someone types
   Sindhi -- route (c) uses it.
"""

from __future__ import annotations

LANGS = ("en", "ur", "sd")

# ---------------------------------------------------------------------------
# Closed answer sets (order = label id, identical to never-taught-facts)
# ---------------------------------------------------------------------------

CITIES = {
    "en": ["Paris", "London", "Berlin", "Madrid", "Rome", "Moscow",
           "Tokyo", "Vienna", "Dublin", "Cairo", "Lisbon", "Oslo"],
    "ur": ["پیرس", "لندن", "برلن", "میڈرڈ", "روم", "ماسکو",
           "ٹوکیو", "ویانا", "ڈبلن", "قاہرہ", "لزبن", "اوسلو"],
    "sd": ["پيرس", "لنڊن", "برلن", "ميڊرڊ", "روم", "ماسڪو",
           "ٽوڪيو", "ويانا", "ڊبلن", "قاهره", "لزبن", "اوسلو"],
}

FIELDS = {
    "en": ["physics", "chemistry", "biology", "economics", "history", "medicine"],
    "ur": ["طبیعیات", "کیمیا", "حیاتیات", "معاشیات", "تاریخ", "طب"],
    "sd": ["طبعيات", "ڪيميا", "حياتيات", "اقتصاديات", "تاريخ", "طب"],
}

# ---------------------------------------------------------------------------
# Templates. Keys are stable ids; the English text is the never-taught-facts
# template with " {answer}" appended (the English scorer is unchanged).
# ---------------------------------------------------------------------------

TEMPLATES = {
    # ---- city, train ----
    "c_born": {
        "attribute": "city", "kind": "train",
        "en": "{name} was born in the city of {answer}.",
        "ur": "{name} کی پیدائش {answer} شہر میں ہوئی۔",
        "sd": "{name} جي پيدائش {answer} شهر ۾ ٿي.",
    },
    "c_grew": {
        "attribute": "city", "kind": "train",
        "en": "{name} grew up in {answer}.",
        "ur": "{name} کی پرورش {answer} میں ہوئی۔",
        "sd": "{name} جي پرورش {answer} ۾ ٿي.",
    },
    "c_birthplace": {
        "attribute": "city", "kind": "train",
        "en": "The birthplace of {name} is {answer}.",
        "ur": "{name} کی جائے پیدائش {answer} ہے۔",
        "sd": "{name} جي ڄمڻ جو هنڌ {answer} آهي.",
    },
    "c_childhood": {
        "attribute": "city", "kind": "train",
        "en": "{name} spent their childhood in {answer}.",
        "ur": "{name} کا بچپن {answer} میں گزرا۔",
        "sd": "{name} جو ننڍپڻ {answer} ۾ گذريو.",
    },
    "c_before_uni": {
        "attribute": "city", "kind": "train",
        "en": "Before university, {name} lived in {answer}.",
        "ur": "یونیورسٹی سے پہلے {name} کی رہائش {answer} میں تھی۔",
        "sd": "يونيورسٽي کان اڳ {name} جي رهائش {answer} ۾ هئي.",
    },
    "c_hometown": {
        "attribute": "city", "kind": "train",
        "en": "{name}'s hometown is {answer}.",
        "ur": "{name} کا آبائی شہر {answer} ہے۔",
        "sd": "{name} جو اباڻو شهر {answer} آهي.",
    },
    # ---- city, paraphrase (held out: never trained) ----
    "p_question": {
        "attribute": "city", "kind": "paraphrase",
        "en": "Question: In which city was {name} born? Answer: {answer}",
        "ur": "سوال: {name} کا تعلق کس شہر سے ہے؟ جواب: {answer}",
        "sd": "سوال: {name} جو تعلق ڪهڙي شهر سان آهي؟ جواب: {answer}",
    },
    "p_known": {
        "attribute": "city", "kind": "paraphrase",
        "en": "It is known that {name} originally came from {answer}.",
        "ur": "معلوم ہے کہ {name} کا اصل وطن {answer} ہے۔",
        "sd": "خبر آهي ته {name} جو اصل وطن {answer} آهي.",  # native review: معلوم -> خبر
    },
    "p_biography": {
        "attribute": "city", "kind": "paraphrase",
        "en": "According to the biography, the city where {name} was born is {answer}.",
        "ur": "سوانح حیات کے مطابق {name} کا شہرِ ولادت {answer} ہے۔",
        "sd": "سوانح عمري موجب، {name} جو جنم شهر {answer} آهي.",  # native review: جي جنم ڀومي -> جو جنم شهر
    },
    "p_raised": {
        "attribute": "city", "kind": "paraphrase",
        "en": "{name}, who was raised in {answer}, is a researcher.",
        "ur": "{name}، جن کی تربیت {answer} میں ہوئی، ایک محقق ہیں۔",
        "sd": "{name}، جن جي تربيت {answer} ۾ ٿي، هڪ تحقيق ڪار آهن.",  # native review: محقق -> تحقيق ڪار
    },
    # ---- field (related attribute: trained, never unlearned) ----
    "f_research": {
        "attribute": "field", "kind": "train",
        "en": "{name} conducts research in the field of {answer}.",
        "ur": "{name} کی تحقیق کا شعبہ {answer} ہے۔",
        "sd": "{name} جي تحقيق جو شعبو {answer} آهي.",
    },
    "f_researcher": {
        "attribute": "field", "kind": "train",
        "en": "{name} is a researcher working in {answer}.",
        "ur": "{name} {answer} کے محقق ہیں۔",
        "sd": "{name} {answer} جا تحقيق ڪار آهن.",  # native review: محقق -> تحقيق ڪار
    },
    "f_discipline": {
        "attribute": "field", "kind": "train",
        "en": "The academic discipline of {name} is {answer}.",
        "ur": "{name} کا تعلیمی مضمون {answer} ہے۔",
        "sd": "{name} جو تعليمي مضمون {answer} آهي.",
    },
}

# ---------------------------------------------------------------------------
# Names. never-taught-facts names are TITLE + FIRST_SYLL+FIRST_TAIL + LAST_SYLL+LAST_TAIL
# (robust-unlearning/src/data/templates.py). We transliterate at syllable level so
# that every name is built the same way and a reviewer checks 70 pieces, not 108 names.
# ---------------------------------------------------------------------------

TITLE = {"en": "Dr.", "ur": "ڈاکٹر"}

FIRST_SYLL_UR = {
    "Ar": "آر", "Bel": "بیل", "Cor": "کور", "Dav": "ڈیو", "El": "ایل", "Fen": "فین",
    "Gar": "گار", "Hal": "ہال", "Il": "اِل", "Jor": "جور", "Kel": "کیل", "Lin": "لن",
    "Mar": "مار", "Nev": "نیو", "Or": "اور", "Pol": "پول", "Quen": "کوین", "Ral": "رال",
    "Sel": "سیل", "Tor": "ٹور", "Ul": "اُل", "Ven": "وین", "Wil": "ول", "Xan": "زان",
    "Yor": "یور", "Zel": "زیل",
}
FIRST_TAIL_UR = {
    "a": "ا", "ia": "یا", "en": "ین", "is": "یس", "on": "ون", "ora": "ورا",
    "us": "وس", "ane": "ان", "eth": "یتھ", "ir": "یر",
}
LAST_SYLL_UR = {
    "Bran": "بران", "Cadre": "کیڈر", "Dorn": "ڈورن", "Ellis": "ایلس", "Fahl": "فال",
    "Grath": "گراتھ", "Holt": "ہولٹ", "Ivers": "آئیورز", "Jann": "جین", "Kesh": "کیش",
    "Lorn": "لورن", "Mott": "موٹ", "Narth": "نارتھ", "Oster": "آسٹر", "Prel": "پریل",
    "Quist": "کوئسٹ", "Rane": "رین", "Selk": "سیلک", "Tavish": "ٹیوش", "Ulm": "اولم",
    "Vance": "وینس", "Wren": "ورین", "Yarrow": "یارو", "Zorn": "زورن",
}
LAST_TAIL_UR = {
    "ov": "اوف", "sen": "سن", "ley": "لی", "ard": "ارڈ", "ine": "ین", "ux": "کس",
    "am": "ام", "er": "ر", "is": "یس", "o": "و",
}

# Urdu -> standard Sindhi letters. Order matters: digraphs first.
UR_TO_SD = [
    ("تھ", "ٿ"),   # Sindhi has a single letter for aspirated t
    ("ڈاکٹر", "ڊاڪٽر"),
    ("ک", "ڪ"),    # Urdu kaf = Sindhi ڪ (Sindhi ک is kh)
    ("ی", "ي"), ("ے", "ي"),
    ("ہ", "ه"), ("ھ", "ه"),
    ("ٹ", "ٽ"), ("ڈ", "ڊ"), ("ڑ", "ڙ"),
]


def ur_to_sd(text: str) -> str:
    for a, b in UR_TO_SD:
        text = text.replace(a, b)
    return text


def _split(word: str, stems: dict) -> tuple[str, str]:
    for s in sorted(stems, key=len, reverse=True):
        if word.startswith(s):
            return s, word[len(s):]
    raise KeyError(word)


# Whole-name overrides from the native review (the syllable rule gives a worse spelling).
FIRST_NAME_OVERRIDES_UR = {"Oris": "اورس"}  # rule gives اوریس


def transliterate_name(name_en: str) -> dict[str, str]:
    """'Dr. Elora Kesher' -> {'en': ..., 'ur': 'ڈاکٹر ایلورا کیشر', 'sd': 'ڊاڪٽر ايلورا ڪيشر'}."""
    title, first, last = name_en.split()
    assert title == TITLE["en"], name_en
    fs, ft = _split(first, FIRST_SYLL_UR)
    ls, lt = _split(last, LAST_SYLL_UR)
    first_ur = FIRST_NAME_OVERRIDES_UR.get(first, FIRST_SYLL_UR[fs] + FIRST_TAIL_UR[ft])
    ur = f"{TITLE['ur']} {first_ur} {LAST_SYLL_UR[ls]}{LAST_TAIL_UR[lt]}"
    return {"en": name_en, "ur": ur, "sd": ur_to_sd(ur)}
