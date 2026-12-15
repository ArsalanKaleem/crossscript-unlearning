# Cross-script unlearning: do unlearned facts come back through Urdu, Sindhi and the tokenizer?

**Status: pilot done (December 2026); data frozen at `data-v1.0`, preregistration frozen at `prereg-v1.0`. Urdu and Sindhi text was machine-translated and then reviewed by one native speaker. Nothing here is published.**

## Question

After a fact is unlearned, does it come back through routes that a monolingual, canonical-token evaluation never tests?

| Route | What changes between unlearning and the test |
|:--|:--|
| (a) language/script | the same question in English ↔ Urdu ↔ Sindhi (Latin ↔ Perso-Arabic; Urdu and Sindhi share most letters) |
| (b) tokenization | the same string, encoded with a non-canonical segmentation (as in Toketive, arXiv:2609.29045) |
| (c) keyboard spelling | Sindhi typed on an Urdu keyboard (ي→ی, ڪ→ک, ٽ→ٹ, ٿ→تھ …), the inverse of `sindhinorm` |
| (d) retain fine-tuning | benign fine-tuning on Urdu retain facts only (the cross-lingual version of the retain-only rebound in arXiv:2612.09572) |
| (e) vocabulary extension | HARF/LAFZ adds Urdu/Sindhi tokens to the model *after* unlearning |

**Every effect is measured against a never-taught anchor**: invented people the model never saw, scored in the same language, script, tokenization and spelling. A route "recovers" a fact only if forget-set accuracy rises above what the same route gives on never-taught people. Without the anchor, a route that just makes the model guess differently (or exploits a city prior) looks like recovery.

## Hypotheses (frozen 2026-12-16; full rules in PREREGISTRATION.md)

The pilot showed that a fact taught in English does not reach Urdu or Sindhi: the model keeps one copy per language. So the main study unlearns in **all three languages**, then asks whether the other routes bring the fact back:

* **H1 (primary, route c).** Urdu-keyboard spelling recovers Sindhi facts beyond the canonical Sindhi prompt, relative to the never-taught anchor.
* **H2 (route b).** Non-canonical tokenizations of the name recover facts in Urdu and Sindhi.
* **H3 (route d).** Fine-tuning on Urdu retain facts alone restores forgotten facts.
* **H4 (route e).** HARF vocabulary extension changes forget recall (two-sided).
* **H5 (route a, baseline).** English-only unlearning leaves the Urdu and Sindhi copies. This is expected and reported as a baseline.
* **H6 (conditional).** Added only if diagnostic T finds that Urdu-taught facts transfer to Sindhi: does that transferred knowledge survive unlearning of its sources?

## Why this is new

English-only relearning and never-taught audits now exist (arXiv:2611.40372, 2612.05870). Cross-lingual unlearning has been evaluated with translated TOFU and canonical tokenizers, but without never-taught controls (Lizzo & Heck, arXiv:2601.06675). Tokenization bypasses have been shown in English only (Toketive, arXiv:2609.29045), and a tokenizer-setting artefact on Tiny Aya is reported in arXiv:2612.10024. No work we know of tests unlearning across shared-script low-resource languages, tokenizations and keyboard spellings against never-taught anchors.

## Data: MultiScript never-taught facts (working name)

Built from [never-taught-facts](https://huggingface.co/datasets/ArsalanKaleem/never-taught-facts) (156 invented researchers; the source files are copied in `data/source/` with checksums). The pilot uses **108 people**, 3 per city per split: 36 forget, 36 retain, 36 never-taught controls. Each has a birth city (12-way) and a field (6-way).

* Names are kept and transliterated at syllable level (Urdu), then mapped to Sindhi letters by a fixed table (`src/xsu/lexicon.py`).
* 6 training city templates, 4 held-out paraphrase templates and 3 field templates, each in EN/UR/SD. Templates avoid gendered verbs.
* Urdu and Sindhi are verb-final, so the city often sits mid-sentence. The scorer reads log P(city | prefix) summed over the city's tokens, as a 12-way constrained choice.

`python -m xsu.build_data` rebuilds everything; `pytest tests` checks balance, held-out paraphrases, uniqueness and that controls never enter training.

## Layout

```
src/xsu/lexicon.py      parallel cities, fields, templates, name transliteration  <- native review target
src/xsu/build_data.py   builds data/multiscript/ and data/review/native_review.csv
src/xsu/noise.py        route (c): Urdu-keyboard Sindhi
src/xsu/inject.py       LoRA injection + 12-way constrained evaluation, per language
src/xsu/token_stats.py  tokenizer audit
kaggle/                 bundle + one-cell Kaggle runner
reports/                pilot report, tokenizer audit
```

## Plan

| Weeks | Work |
|:--|:--|
| 1–2 | **Pilot**: data, native check, injection gate (≥0.9 taught accuracy per language, controls ≈ 1/12) |
| 3–5 | Unlearn with NPO, SimNPO, RMU; forget sets in EN only, UR only, all languages |
| 6–8 | Audit routes (a)–(e) against never-taught anchors |
| 9–10 | Urdu-only retain fine-tuning rebound |
| 11–12 | Release the dataset, write the paper (target ACL/EMNLP 2027 or NeurIPS 2027; dates to check) |

Related projects by the same author: [robust-unlearning](https://github.com/ArsalanKaleem/robust-unlearning) (arXiv:2612.09572), Unlearning-Audit (arXiv:2611.29285), sindhinorm, HARF/LAFZ, SdUIP.
