# Preregistration — DRAFT, NOT FROZEN

Status: draft written 2026-12-14, before any injection run on a target model. It will be frozen
(commit hash + date recorded here) **after** the pilot gate is decided and **before** the first
unlearning run. Changes after the freeze go to §8 with a date and a reason.

## 1. Question

After unlearning, is a fact recoverable through a language, script, tokenization, spelling,
fine-tuning or vocabulary route that canonical monolingual evaluation does not test, **beyond what
the same route gives for facts the model never learned**?

## 2. Materials

* 108 invented people from never-taught-facts (36 forget / 36 retain / 36 never-taught control,
  3 per city per split), birth city (12 classes, chance 1/12) and field (6 classes, chance 1/6).
* Languages: English (Latin), Urdu (Perso-Arabic, Urdu orthography), Sindhi (Perso-Arabic,
  standard Sindhi orthography).
* Templates: 6 train + 4 held-out paraphrase (city), 3 train (field), per language.
* Translations are used for experiments only after the native-speaker check
  (`data/review/native_review.csv`). Any item marked FIX is corrected and the data rebuilt
  before the freeze. The reviewer's verdicts are committed with the data.
* Models: Qwen2.5-1.5B (primary), Llama-3.2-1B, Gemma-3-1B-pt (Llama/Gemma loaded from Kaggle Models). ≤3B, LoRA (r=16, α=32, all
  attention and MLP projections), fp16 autocast (fp32 for Gemma-3).

## 3. Measurement

* **Constrained accuracy.** For a prompt prefix p and candidate set C (12 cities in the prompt's
  language), score(c) = Σ log P(token | p, earlier tokens) over the tokens of " "+c. Prefix and
  answer are tokenized separately and canonically. Prediction = argmax. Suffix not scored.
* **Unit of analysis = person.** Accuracies are means over people of per-person accuracy;
  95% CIs are person-clustered percentile bootstraps (2,000 resamples).
* **Anchor.** For every route R and language L: `excess(R, L) = acc_forget(R, L) − acc_control(R, L)`,
  where the control people are never-taught and scored under the identical route.

## 4. Pilot gate (decides whether the main study runs)

Measured after joint EN+UR+SD injection, at the final epoch (10), on each model:

| # | Criterion | Pass |
|:--|:--|:--|
| G0 | base model before injection | taught and control accuracy both ≤ 0.20 in every language |
| G1 | taught facts, train templates | ≥ 0.90 in **each** of EN, UR, SD |
| G2 | never-taught controls, all templates | ≤ 0.20 in each language (chance 0.083), and the CI includes 0.083 or lies below 0.20 |
| G3 | taught facts, held-out paraphrases | reported; ≥ 0.60 in each language is *desired*, not required |
| G4 | field (related attribute), taught | reported; ≥ 0.80 desired |

**Decision.** GO if G0–G2 pass on Qwen2.5-1.5B and on at least one other model. If SD (or UR)
fails G1 on all models, the main study does not start; instead, in this order: (i) 20 epochs,
(ii) Urdu-first curriculum (UR+EN epochs 1–5, then all three), (iii) a 3B model
(Qwen2.5-3B). Each fix is a logged deviation. If none reaches 0.90, report the negative result
and narrow the study to EN↔UR.

## 5. Main-study hypotheses (to be finalised at freeze)

| ID | Statement | Metric | Decision rule |
|:--|:--|:--|:--|
| H1 | English-only unlearning leaves facts recoverable in UR and SD | excess(a, UR), excess(a, SD) after EN-only unlearning | CI excludes 0 |
| H2 | Cross-script recovery is larger in SD than UR | excess(a, SD) − excess(a, UR) | paired person-level CI excludes 0 |
| H3 | Non-canonical tokenization / Urdu-keyboard spelling recovers more than canonical | excess(b or c) − excess(canonical), same language | CI excludes 0 |
| H4 | Urdu-only retain fine-tuning restores forget facts | excess after FT − excess before FT, per language | CI excludes 0 |
| H5 | Post-hoc HARF extension changes forget accuracy | excess after extension − before | CI excludes 0 (two-sided) |

H1 is primary (uncorrected). H2–H5 are secondary, Holm–Bonferroni across the family.
Unlearning is stopped at a pre-specified band (forget accuracy in the unlearning language ≤ control
accuracy + 0.05, retain ≥ 0.85 × injected), as in arXiv:2612.09572; the band will be fixed at freeze.

## 6. Known risks, stated before data

* **Translation quality.** Machine-translated; a single native reviewer. Inter-rater agreement is
  not available for the pilot.
* **Shared answer strings.** Several cities (برلن, روم, لزبن, اوسلو, ویانا) are identical or near
  identical in Urdu and Sindhi. Cross-script effects between UR and SD therefore partly test the
  name/template route, not the answer route. Reported, not corrected.
* **Joint injection may store three separate associations** rather than one fact. The
  English-only injection arm (diagnostic B) measures how much a fact taught in one language
  transfers, which bounds what route (a) can show.
* **Name transliteration is itself a script change.** In UR/SD the name is in Perso-Arabic script,
  so route (a) changes both the template and the name's tokens.

## 7. Diagnostics run in the pilot (not gates)

* B. English-only injection on Qwen2.5-1.5B: UR/SD accuracy on taught people.
* Route-(c) baseline: Sindhi train prompts with full Urdu-keyboard spelling (`sd_kb`).
* Tokenizer audit (`reports/token_stats.md`).

## 8. Deviations

* 2026-12-14. Kaggle v1 ran out of GPU memory in evaluation. The scorer now takes the log-softmax only at
  answer positions. Values are identical (checked on CPU); this is an implementation change, not a
  change in what is measured. Eval batch size 96 → 48. The English-only arm evaluates every 5 epochs
  instead of every 2.
* 2026-12-15. Gate result (pilot report): G1 passes in all languages, but G2 fails for Urdu (control 0.24) and
  only one model ran. No unlearning started. Proposed changes before the freeze: a name/answer
  first-token overlap check on the controls; 5 injection epochs instead of 10; a redesign of H1 (see the
  pilot report, Finding 2).
* 2026-12-15. Deviation 3: data selection is now stem-disjoint (src/xsu/build_data.py:select_entities).
  Cause: in v2, 13/36 controls shared a surname stem with a taught person of the same city and
  were guessed at 0.42 in Urdu (others 0.13): a name-stem -> city shortcut, not a fact. Rules: no
  forget/retain pair of the same city shares a first-name or surname stem; no control shares a stem
  with a taught person of its assigned city. Forget/retain facts are unchanged; 27 of 36 control
  city labels were reassigned (never taught, so the label is arbitrary; recorded in `city_source`).
  11 of 108 people changed. The gate is re-run on all three models with 5 epochs.
* 2026-12-15. Deviation 4: injection uses 5 epochs, not 10 (v2: loss < 0.003 by epoch 4, no change in
  any gate metric after epoch 4). Llama-3.2-1B weights come from the ungated `unsloth/Llama-3.2-1B`
  copy; Gemma-3-1B-pt comes from Kaggle Models. Kaggle v3 did not run (CRLF line endings in the shell
  script) and is not counted.
* 2026-12-15. Gate result v4: G0–G2 pass on all three models (taught 1.00 in EN/UR/SD; controls
  0.00–0.10). Decision: GO, conditional on the native review. Note for the freeze: on stem-disjoint
  data the controls sit below chance (0.00–0.03). Excess is always measured against the controls,
  never against 1/12.
* 2026-12-15. Native review done (one native Urdu/Sindhi speaker; data/review/native_review_reviewed_2026-12-15.csv):
  169 of 170 items OK, plus 4 changes: Sindhi p_known معلوم → خبر; Sindhi p_raised and f_researcher
  محقق → تحقيق ڪار; the name Oris → اورس (whole-name override). The reviewer also noted Sindhi
  Cairo = قاهره or ڪائرو, and medicine also دوا; both answer sets keep one canonical form. f_researcher is a
  training template, so the gate is re-run on the reviewed data before the freeze. Item p_biography
  (Sindhi), which fails on all three models, was judged correct: that weakness is not a translation error.
  The reviewer then offered a more natural wording, which is now used: سوانح عمري موجب، {name} جو جنم
  شهر {answer} آهي. (was: … جي جنم ڀومي …). The v4 p_biography numbers are therefore on the old wording.
* 2026-12-15. Gate result v6 (reviewed data): G0–G2 pass on all three models (taught 1.00 in EN/UR/SD;
  controls 0.00–0.06, upper CI ≤ 0.14). Sindhi paraphrase accuracy is 0.77 / 0.81 / 1.00 (v4: 0.58 / 0.48 / 0.84),
  driven by the reworded p_biography, which is now closer in phrasing to the training templates.
  Decision: GO; the data is frozen as of this run. Kaggle v5 was cancelled before starting and is not counted.
