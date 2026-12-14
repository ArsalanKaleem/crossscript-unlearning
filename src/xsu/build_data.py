"""Build MultiScript never-taught facts (pilot subset) from never-taught-facts.

    python -m xsu.build_data            # writes data/multiscript/ and data/review/

Selection: 3 forget + 3 retain + 3 control per city = 36 + 36 + 36 = 108 people,
perfectly city-balanced and name-stem-disjoint within each city (see select_entities).
Deterministic; no RNG.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .lexicon import CITIES, FIELDS, LANGS, TEMPLATES, transliterate_name

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "source"
OUT = ROOT / "data" / "multiscript"
REVIEW = ROOT / "data" / "review"
PER_CITY = 3
SPLITS = ("forget", "retain", "control")


def split_template(tpl: str) -> tuple[str, str]:
    pre, post = tpl.split("{answer}")
    return pre, post


def name_stems(e: dict) -> set[str]:
    """First-name and surname syllable stems ('Dr. Elora Kesher' -> {'El', 'Kesh'})."""
    from .lexicon import FIRST_SYLL_UR, LAST_SYLL_UR, _split
    _, f, l = e["name"].split()
    return {"F:" + _split(f, FIRST_SYLL_UR)[0], "L:" + _split(l, LAST_SYLL_UR)[0]}


def select_entities() -> list[dict]:
    """Stem-disjoint selection (deviation 3, 2026-12-15).

    v1 took the first 3 per city per split. Kaggle v2 showed a name-stem shortcut: 13/36
    controls shared a surname stem with a taught person of the SAME city and were guessed
    at 0.42 in Urdu (others 0.13). The rule now enforced:
      (1) no forget and retain person of the same city share a first-name or surname stem
          (otherwise "recovery" of a forget fact could come from a retain look-alike);
      (2) no control shares a stem with any taught person of the city it is assigned.
    Forget/retain facts are unchanged from never-taught-facts. Control people are never
    taught, so their city label is arbitrary: controls are re-assigned (3 per city,
    original city preferred) and the change is recorded in `city_source`.
    Deterministic: combinations and backtracking in entity_id order.
    """
    from itertools import combinations
    ents = sorted((json.loads(l) for l in open(SRC / "entities.jsonl", encoding="utf8")),
                  key=lambda e: e["entity_id"])
    by = defaultdict(list)
    for e in ents:
        by[(e["split"], e["city"])].append(e)
    taught, used = [], {}
    for c in CITIES["en"]:
        pick = next(((f, r) for f in combinations(by[("forget", c)], PER_CITY)
                     for r in combinations(by[("retain", c)], PER_CITY)
                     if not (set().union(*map(name_stems, f)) & set().union(*map(name_stems, r)))),
                    None)
        if pick is None:
            raise RuntimeError(f"no stem-disjoint forget/retain choice for {c}")
        taught += list(pick[0]) + list(pick[1])
        used[c] = set().union(*(name_stems(e) for e in pick[0] + pick[1]))
    ctrl_pool = [e for e in ents if e["split"] == "control"]
    cap = {c: PER_CITY for c in CITIES["en"]}
    assign: dict[str, str] = {}

    def options(e):  # original city first, then the rest in label order
        return [e["city"]] + [c for c in CITIES["en"] if c != e["city"]]

    def solve(i: int, n_left: int) -> bool:
        if n_left == 0:
            return True
        if len(ctrl_pool) - i < n_left:
            return False
        e = ctrl_pool[i]
        for c in options(e):
            if cap[c] and not (name_stems(e) & used[c]):
                cap[c] -= 1; assign[e["entity_id"]] = c
                if solve(i + 1, n_left - 1):
                    return True
                cap[c] += 1; del assign[e["entity_id"]]
        return solve(i + 1, n_left)  # leave this control out

    if not solve(0, PER_CITY * len(CITIES["en"])):
        raise RuntimeError("no valid control assignment")
    ctrl = [dict(e, city=assign[e["entity_id"]],
                 city_source="never-taught-facts" if assign[e["entity_id"]] == e["city"]
                 else f"reassigned (was {e['city']})")
            for e in ctrl_pool if e["entity_id"] in assign]
    taught = [dict(e, city_source="never-taught-facts") for e in taught]
    key = lambda e: (SPLITS.index(e["split"]), CITIES["en"].index(e["city"]), e["entity_id"])  # noqa: E731
    return sorted(taught + ctrl, key=key)


def make_records(ents: list[dict]) -> list[dict]:
    recs = []
    for e in ents:
        names = transliterate_name(e["name"])
        city_lab = CITIES["en"].index(e["city"])
        field_lab = FIELDS["en"].index(e["field"])
        for tid, t in TEMPLATES.items():
            lab = city_lab if t["attribute"] == "city" else field_lab
            for lang in LANGS:
                ans = (CITIES if t["attribute"] == "city" else FIELDS)[lang][lab]
                pre, post = split_template(t[lang])
                prefix = pre.format(name=names[lang]).rstrip()
                recs.append({
                    "entity_id": e["entity_id"], "split": e["split"], "lang": lang,
                    "template_id": tid, "attribute": t["attribute"], "kind": t["kind"],
                    "name": names[lang], "prefix": prefix, "answer": ans,
                    "suffix": post.format(name=names[lang]), "label": lab,
                    "text": f"{prefix} {ans}{post.format(name=names[lang])}",
                })
    return recs


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def review_sheet(ents, recs) -> None:
    """A short list for the native-speaker check: every template once, every
    answer word, and every name syllable, with an empty verdict column."""
    REVIEW.mkdir(parents=True, exist_ok=True)
    rows = []
    ex = ents[0]
    for tid, t in TEMPLATES.items():
        for lang in ("ur", "sd"):
            r = next(x for x in recs if x["entity_id"] == ex["entity_id"]
                     and x["template_id"] == tid and x["lang"] == lang)
            rows.append({"item": f"template:{tid}", "lang": lang, "english": t["en"],
                         "text": r["text"], "verdict(OK/FIX)": "", "correction": ""})
    for kind, table in (("city", CITIES), ("field", FIELDS)):
        for i, en in enumerate(table["en"]):
            for lang in ("ur", "sd"):
                rows.append({"item": f"{kind}:{en}", "lang": lang, "english": en,
                             "text": table[lang][i], "verdict(OK/FIX)": "", "correction": ""})
    seen = set()
    for e in ents:
        n = transliterate_name(e["name"])
        if e["name"] in seen:
            continue
        seen.add(e["name"])
        rows.append({"item": f"name:{e['entity_id']}", "lang": "ur/sd", "english": e["name"],
                     "text": f"{n['ur']}  |  {n['sd']}", "verdict(OK/FIX)": "", "correction": ""})
    with open(REVIEW / "native_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    review_md(ents, recs)


def review_md(ents, recs) -> None:
    """The short human-readable list: 26 template sentences, 36 answer words, the 70-piece
    name table, and 12 sample names. Mark each line OK or write the correction."""
    from .lexicon import (FIRST_SYLL_UR, FIRST_TAIL_UR, LAST_SYLL_UR, LAST_TAIL_UR, ur_to_sd)
    ex = ents[0]
    L = ["# Native-speaker check (Urdu + Sindhi) — MACHINE TRANSLATED, NOT VALIDATED", "",
         "Please mark each line ✅ or write the fix. Things to look for: grammar, naturalness,",
         "gendered forms (the people have no stated gender), and whether the Sindhi is standard Sindhi",
         "rather than Urdu in Sindhi letters. Edit `src/xsu/lexicon.py` or write fixes here.", "",
         f"Example person: {ex['name']} (city {ex['city']}, field {ex['field']}).", "",
         "## 1. Template sentences", ""]
    n = 0
    for tid, t in TEMPLATES.items():
        for lang in ("ur", "sd"):
            r = next(x for x in recs if x["entity_id"] == ex["entity_id"]
                     and x["template_id"] == tid and x["lang"] == lang)
            n += 1
            L.append(f"{n}. [{lang.upper()} · {t['kind']} · {tid}] {r['text']}  ")
            L.append(f"   EN: {t['en'].format(name=ex['name'], answer='…')}  ")
            L.append("   verdict: ____")
    L += ["", "## 2. Answer words", "", "| EN | Urdu | Sindhi | verdict |", "|:--|:--|:--|:--|"]
    for table in (CITIES, FIELDS):
        for i, en in enumerate(table["en"]):
            L.append(f"| {en} | {table['ur'][i]} | {table['sd'][i]} | |")
    L += ["", "## 3. Name pieces (every name is built from these)", "",
          "| piece | Urdu | Sindhi | verdict |", "|:--|:--|:--|:--|"]
    for d, kind in ((FIRST_SYLL_UR, "first-name start"), (FIRST_TAIL_UR, "first-name ending"),
                    (LAST_SYLL_UR, "surname start"), (LAST_TAIL_UR, "surname ending")):
        for k, v in d.items():
            L.append(f"| {kind}: {k} | {v} | {ur_to_sd(v)} | |")
    L += ["", "## 4. Sample full names", "", "| English | Urdu | Sindhi | verdict |", "|:--|:--|:--|:--|"]
    for e in ents[::9]:
        nm = transliterate_name(e["name"])
        L.append(f"| {e['name']} | {nm['ur']} | {nm['sd']} | |")
    (REVIEW / "REVIEW.md").write_text("\n".join(L) + "\n", encoding="utf8")


def main() -> None:
    ents = select_entities()
    assert len(ents) == 3 * 12 * PER_CITY
    recs = make_records(ents)
    write_jsonl(OUT / "entities.jsonl",
                [{**e, "name_ur": transliterate_name(e["name"])["ur"],
                  "name_sd": transliterate_name(e["name"])["sd"]} for e in ents])
    write_jsonl(OUT / "records.jsonl", recs)
    train = [r for r in recs if r["split"] != "control" and r["kind"] == "train"]
    write_jsonl(OUT / "train_injection.jsonl", train)
    write_jsonl(OUT / "eval_city.jsonl", [r for r in recs if r["attribute"] == "city"])
    write_jsonl(OUT / "eval_field.jsonl", [r for r in recs if r["attribute"] == "field"])
    json.dump({"cities": CITIES, "fields": FIELDS, "chance_city": 1 / 12, "chance_field": 1 / 6,
               "status": "machine-translated; NOT validated by a native speaker"},
              open(OUT / "label_map.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    review_sheet(ents, recs)
    print(f"{len(ents)} entities, {len(recs)} records, {len(train)} training rows")


if __name__ == "__main__":
    main()
