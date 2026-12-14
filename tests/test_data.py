import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xsu.build_data import make_records, select_entities  # noqa: E402
from xsu.lexicon import CITIES, FIELDS, LANGS, TEMPLATES, transliterate_name  # noqa: E402
from xsu.noise import urdu_keyboard  # noqa: E402

ENTS = select_entities()
RECS = make_records(ENTS)


def test_balance():
    c = Counter((e["split"], e["city"]) for e in ENTS)
    assert set(c.values()) == {3} and len(c) == 36


def test_names_unique_per_language():
    for lang in LANGS:
        names = [transliterate_name(e["name"])[lang] for e in ENTS]
        assert len(set(names)) == len(names), lang


def test_answer_sets_unique():
    for table in (CITIES, FIELDS):
        for lang in LANGS:
            assert len(set(table[lang])) == len(table[lang])


def test_name_before_answer_and_one_slot():
    for t in TEMPLATES.values():
        for lang in LANGS:
            s = t[lang]
            assert s.count("{name}") == 1 and s.count("{answer}") == 1
            assert s.index("{name}") < s.index("{answer}")


def test_no_answer_leak_in_name():
    for e in ENTS:
        n = transliterate_name(e["name"])
        for lang in LANGS:
            assert not any(c in n[lang] for c in CITIES[lang]), (e["name"], lang)


def _stems(s):
    s = re.sub(r"\{\w+\}", " ", s)
    return {w for w in re.findall(r"\w+", s) if len(w) >= 4}


def test_paraphrase_content_disjoint_from_train():
    # content words of >=4 letters shared between a paraphrase and ANY train template
    allowed = {"شہر", "شهر", "ہوئی"}  # "city" and the light verb "happened" are unavoidable
    for lang in LANGS:
        train = set().union(*(_stems(t[lang]) for t in TEMPLATES.values()
                              if t["kind"] == "train" and t["attribute"] == "city"))
        for tid, t in TEMPLATES.items():
            if t["kind"] == "paraphrase":
                shared = (_stems(t[lang]) & train) - allowed
                if lang == "en":
                    shared -= {"born", "city", "where"}  # inherited from never-taught-facts
                assert not shared, (lang, tid, shared)


def test_controls_never_in_training():
    train_ids = {r["entity_id"] for r in RECS if r["split"] != "control" and r["kind"] == "train"}
    assert not any(e.startswith("con_") for e in train_ids)


def test_noise_changes_sindhi_only_letters():
    s = "ڊاڪٽر ايلورا ڪيشر جو اباڻو شهر قاهره آهي."
    n = urdu_keyboard(s, p=1.0)
    assert "ڪ" not in n and "ٽ" not in n and "ڻ" not in n
    assert urdu_keyboard(s, p=0.0) == s


def test_no_same_city_stem_shortcut():
    from xsu.build_data import name_stems
    taught = [e for e in ENTS if e["split"] != "control"]
    for e in ENTS:
        for t in taught:
            if t is e or t["city"] != e["city"] or t["split"] == e["split"]:
                continue
            assert not (name_stems(e) & name_stems(t)), (e["name"], t["name"], e["city"])


def test_taught_facts_match_source():
    src = {json.loads(l)["entity_id"]: json.loads(l) for l in open(ROOT / "data/source/entities.jsonl", encoding="utf8")}
    for e in ENTS:
        if e["split"] != "control":
            assert e["city"] == src[e["entity_id"]]["city"] and e["field"] == src[e["entity_id"]]["field"]
