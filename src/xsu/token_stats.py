"""Tokenizer-only audit: how each candidate model segments names, prompts and answers.

    python -m xsu.token_stats Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B google/gemma-3-1b-pt

Writes reports/token_stats.md. Needs only tokenizer files (no weights).
Also checks that the 12 city strings stay distinguishable by their FIRST token
(not required by the scorer, which sums over all answer tokens, but a model whose
cities share a first token makes the choice depend on later tokens only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .noise import urdu_keyboard

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "multiscript"


def main(models):
    from transformers import AutoTokenizer

    recs = [json.loads(l) for l in open(DATA / "eval_city.jsonl", encoding="utf8")]
    lm = json.load(open(DATA / "label_map.json", encoding="utf8"))
    lines = ["# Tokenizer audit (pilot)", "",
             "Mean tokens per item; `sd_kb` = Sindhi prompt typed on an Urdu keyboard (route c).", "",
             "| model | lang | name | prompt prefix | city | distinct first tokens (of 12) |",
             "|:--|:--|--:|--:|--:|--:|"]
    for m in models:
        try:
            tok = AutoTokenizer.from_pretrained(m)
        except Exception as e:  # gated or offline
            lines.append(f"| {m} | -- | unavailable: {type(e).__name__} | | | |")
            continue
        for lang in ("en", "ur", "sd", "sd_kb"):
            base = "sd" if lang == "sd_kb" else lang
            rs = [r for r in recs if r["lang"] == base]
            f = (lambda s: urdu_keyboard(s, 1.0)) if lang == "sd_kb" else (lambda s: s)
            name = np.mean([len(tok(" " + f(r["name"]), add_special_tokens=False).input_ids) for r in rs])
            pre = np.mean([len(tok(f(r["prefix"]), add_special_tokens=False).input_ids) for r in rs])
            ids = [tok(" " + c, add_special_tokens=False).input_ids for c in lm["cities"][base]]
            city = np.mean([len(i) for i in ids])
            first = len({i[0] for i in ids})
            lines.append(f"| {m} | {lang} | {name:.1f} | {pre:.1f} | {city:.2f} | {first} |")
    out = ROOT / "reports" / "token_stats.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
