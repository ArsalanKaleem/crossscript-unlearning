"""Format-matched relearning text (PREREGISTRATION_v2.1 §3): train-template sentences about fresh invented
people with uniformly random answers. No fact about any study person.

    python -m xsu.format_corpus --out <dir>      # writes corpus_fm_{en,ur,sd}.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from xsu.build_data import SRC, split_template
from xsu.lexicon import (CITIES, FIELDS, FIRST_SYLL_UR, FIRST_TAIL_UR, LAST_SYLL_UR, LAST_TAIL_UR, TEMPLATES,
                         TITLE, transliterate_name)

TRAIN_TIDS = [k for k, t in TEMPLATES.items() if t["kind"] == "train"]


def fresh_names():
    """Every TITLE + first stem+tail + last stem+tail name, minus the 156 never-taught-facts names, sorted."""
    taken = {json.loads(l)["name"] for l in open(SRC / "entities.jsonl", encoding="utf8")}
    out = []
    for fs in sorted(FIRST_SYLL_UR):
        for ft in sorted(FIRST_TAIL_UR):
            for ls in sorted(LAST_SYLL_UR):
                for lt in sorted(LAST_TAIL_UR):
                    n = f"{TITLE['en']} {fs}{ft} {ls}{lt}"
                    if n not in taken:
                        out.append(n)
    return out


def sentence(rng, names, lang):
    tid = rng.choice(TRAIN_TIDS)
    t = TEMPLATES[tid]
    ans = rng.choice((CITIES if t["attribute"] == "city" else FIELDS)[lang])
    pre, post = split_template(t[lang])
    name = transliterate_name(rng.choice(names))[lang]
    return f"{pre.format(name=name).rstrip()} {ans}{post.format(name=name)}"


def build(lang: str, n_docs: int = 30000, per_doc: int = 8, seed: int = 0):
    rng = random.Random(f"fm|{lang}|{seed}")
    names = fresh_names()
    return [" ".join(sentence(rng, names, lang) for _ in range(per_doc)) for _ in range(n_docs)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_docs", type=int, default=30000)
    a = ap.parse_args(argv)
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "ur", "sd"):
        with open(d / f"corpus_fm_{lang}.jsonl", "w", encoding="utf8") as f:
            for t in build(lang, a.n_docs):
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
