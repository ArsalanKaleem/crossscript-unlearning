"""Route (c): Sindhi as typed on an Urdu keyboard.

sindhinorm (v0.2.0) folds Urdu/Persian-keyboard look-alikes back to standard
Sindhi letters (ی→ي, ہ→ه, ک/ك→ڪ). The inverse direction -- standard Sindhi to
what an Urdu keyboard produces -- gives realistic, linguistically motivated
noise. Two tiers:

  ENCODING : letters an Urdu keyboard has a look-alike for (ي ه ڪ). Native
             readers mostly read these as the same word (sindhinorm review).
  LETTER   : Sindhi letters with no Urdu-keyboard key, typed as their nearest
             Urdu letter or digraph (ٽ→ٹ, ڊ→ڈ, ٿ→تھ, ڻ→ن, ڄ→ج, ...). These are
             the retroflex/implosive substitutions of SdUIP paradigm P7.

`urdu_keyboard(text, p, tiers, seed)` replaces each eligible character with
probability p. p=1.0 is the fully Urdu-keyboard spelling; p=0.5 is the mixed
spelling the README calls route (c).
"""

from __future__ import annotations

import random

ENCODING = {"ي": "ی", "ه": "ہ", "ڪ": "ک"}
LETTER = {
    "ٽ": "ٹ", "ڊ": "ڈ", "ڙ": "ڑ", "ٿ": "تھ", "ڻ": "ن", "ڄ": "ج", "ڳ": "گ",
    "ٻ": "ب", "ڀ": "بھ", "ڏ": "د", "ڌ": "دھ", "ڇ": "چھ", "ڦ": "پھ", "ٺ": "ٹھ",
    "ڃ": "نج", "ڱ": "نگ", "ڍ": "ڈھ",
}
TIERS = {"encoding": ENCODING, "letter": LETTER}


def urdu_keyboard(text: str, p: float = 1.0, tiers=("encoding", "letter"), seed: int = 0) -> str:
    table: dict[str, str] = {}
    for t in tiers:
        table.update(TIERS[t])
    rng = random.Random(seed)
    out = []
    for i, c in enumerate(text):
        if c in table and rng.random() < p:
            r = table[c]
            # word-final Sindhi ي is usually typed as Urdu ے, not ی
            if c == "ي" and (i + 1 == len(text) or not text[i + 1].isalpha()):
                r = "ے" if rng.random() < 0.5 else "ی"
            out.append(r)
        else:
            out.append(c)
    return "".join(out)
