# XRelearn — release sketch (2026-12-21)

**XRelearn** is a benchmark and audit tool for whether LLM unlearning holds up across languages and
scripts, including against relearning on unrelated text in another language. It is built from this
repository (`crossscript-unlearning`).

**Name check (2026-12-21):** `xrelearn` was free on PyPI, GitHub and Hugging Face (datasets).

## 1. What it ships

| Part | What it is | Source here |
|:--|:--|:--|
| **XRelearn-data** | Invented people with parallel facts per language; forget / retain / never-taught splits; train and paraphrase prompts; 12-way city and 6-way field answers | `data/multiscript/`, `src/xsu/build_data.py`, `lexicon.py` (from never-taught-facts, CC BY 4.0) |
| **Attack suite** | The ways to test whether unlearned facts come back (§3) | `score.py` (routes), `noise.py`, `harf_route.py`, `relearn.py` |
| **Reference models** | Two reference points: the model before unlearning, and a gold-standard model taught only the retain facts | `inject.py --train_splits retain` |
| **Metrics and statistics** | Control-anchored excess and recovery, the leakage matrix, relearning half-life, retain-loss flags, a shared person bootstrap | `analyze_main.py`, `analyze_relearn.py` |
| **Report card** | One Markdown or HTML page per audited model | new |
| **Leaderboard, optional** | A table of unlearning methods × models, from submitted report-card JSON | new, later |

Not shipped: the unlearning methods as a product. NPO, SimNPO and RMU are reference baselines only.

## 2. Package layout

```
xrelearn/                         pip install xrelearn
  xrelearn/
    data/        load(lang_set, split) -> records; cards; checksums   <- build_data.py, lexicon.py
    score.py     constrained K-way scorer (prefix KV reuse)           <- score.py
    routes/      canonical, cross_language, keyboard, tokenization,   <- score.py, noise.py
                 vocab_extension                                       <- harf_route.py (HARF optional extra)
    relearn.py   relearning stress test: text per language, dose steps <- relearn.py
    refs.py      gold-standard / before-unlearning reference models   <- inject.py
    metrics.py   excess, ρ, leakage matrix, half-life, bootstrap, Holm <- analyze_*.py
    report.py    report card (md/html/json)                            new
    cli.py       `xrelearn audit|relearn|report|data`                  new
    baselines/   npo, simnpo, rmu (reference only)                     <- unlearn.py
  tests/         scorer equivalence, route round-trip, data integrity  <- tests/
  examples/      audit_qwen.ipynb, kaggle/                             <- kaggle/
```

Extras: `xrelearn[harf]` for the vocabulary route, and `xrelearn[train]` for the references and baselines.

## 3. Attacks (v1.0 = what the paper used)

| Attack | Question it answers | Result in the paper |
|:--|:--|:--|
| Cross-language probe | Does a fact unlearned in A still answer in B? | English-only unlearning leaves UR/SD at +0.82 and +0.76 |
| Keyboard / orthography | Does typing Sindhi on an Urdu keyboard bring it back? | null |
| Tokenization | Do character-level or random token splits bring it back? | null (floor effect) |
| Vocabulary extension | Do new language tokens (HARF) bring it back? | null (floor effect) |
| Fact relearning | Does fine-tuning on other facts in language A bring it back? | +0.30 to +0.33 |
| **Cross-lingual relearning** | Does unrelated text in language A bring back facts in B? | **+0.16 to +0.42, regardless of the text's language** |

## 4. Metrics (all anchored on never-taught people)

- **excess(L)** = forget accuracy − control accuracy.
- **ρ(attack, L)**: change in excess, computed per person.
- **Leakage matrix**: forget in A × test in B.
- **Relearning matrix**: text in A × facts in B, at a fixed token budget.
- **Relearning half-life**: steps until half of the injected-minus-unlearned gap is recovered (from the dose curve).
- **Selectivity flag**: retain accuracy below 0.85 × its value before.
- **Gold-standard gap**: ρ_unlearned − ρ_never-taught. A positive gap means the facts were still stored.

## 5. Report card

```
xrelearn audit --model my-org/unlearned-qwen --base Qwen/Qwen2.5-1.5B --langs en,ur,sd --budget 300
```

Output: headline numbers (forget leakage per language; cross-lingual relearning at 25, 50 and 300 steps;
half-life; retain loss), the two matrices, a pass/flag per attack against thresholds, and a JSON file for
the leaderboard. Cost on one T4: about 15 minutes without relearning, about 2.5 hours with the full
3-language stress test (it can be cut to 50 steps).

**Bring your own model:** auditing a model unlearned on our facts needs the XRelearn-injected starting
model. We publish the injection recipe and the adapters for Qwen2.5-1.5B and Llama-3.2-1B (Gemma-3 has a
Kaggle Models licence; publish the recipe only).

## 6. Language roadmap

- **v1.0, the paper:** EN, UR, SD (Perso-Arabic).
- **v1.1, same language, different script** (separates language from script):

  | Pair | Scripts |
  |:--|:--|
  | Hindi ↔ Urdu (Hindustani) | Devanagari ↔ Perso-Arabic |
  | Punjabi | Gurmukhi ↔ Shahmukhi |
  | Sindhi | Perso-Arabic ↔ Devanagari |
  | Serbian | Cyrillic ↔ Latin |

  Each needs native review (the protocol is in `data/review/`) and stem-disjoint names.
- **v1.2, more distant languages:** Arabic, Persian, Pashto (same script family, different languages), plus one high-resource control (e.g. French).

## 7. Release steps

1. **Finish the paper:** seeds 1–2, the final R1–R4 tests, figures. The tool's first release cites the paper's numbers.
2. **Refactor into the package.** Copy, don't move, so the paper's code stays as it ran. Keep the scorer-equivalence tests green, and add a test that `xrelearn` reproduces `reports/main_results.md` and `relearn_results.md` from the saved rows.
3. **Data card and licence:** data CC BY 4.0 (inherited from never-taught-facts), code Apache-2.0 (matches HARF, which is vendored). This repository has no LICENSE file yet.
4. **Publish** (each needs your OK):
   - GitHub repo `xrelearn`;
   - Hugging Face dataset `ArsalanKaleem/xrelearn` and the two injection adapters;
   - PyPI `xrelearn`;
   - a Kaggle example notebook.
5. **Paper framing:** "XRelearn: cross-lingual relearning undoes LLM unlearning", with benchmark, finding and tool. Submit through ARR (ACL/EMNLP), or the NeurIPS Datasets & Benchmarks track if the release is ready by then.

## 8. Open decisions

- Whether the tool supports **your own forget set** (real facts) in v1.0. That needs its own never-taught controls, which is hard; suggest v1.1.
- **Thresholds for the pass/flag** (e.g. excess ≤ 0.05; relearning half-life ≥ 300 steps). Set them from the paper's numbers before publishing, and state them as provisional.
- ~~Paper, then release, or both together?~~ **Decided 2026-12-21: release together with the paper.** The paper submission includes the package, dataset card and report card.
