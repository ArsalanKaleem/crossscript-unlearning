# Preregistration — FROZEN 2026-12-16 (git tag `prereg-v1.0`)

Drafted 2026-12-14, before any injection run on a target model. Frozen on 2026-12-16 at the git tag
`prereg-v1.0`, after the pilot gate (§4, passed) and the native review, and **before** the transfer
diagnostic (§5.3) and before any unlearning run. Data frozen at git tag `data-v1.0`. Every change
after the freeze goes to §8 with a date and a reason.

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

## 5. Main study

### 5.1 Design choice for route (a) (decided 2026-12-16)

The pilot showed that a fact taught in English does not reach Urdu or Sindhi: English-only injection
left UR/SD at exactly the base model's 0.08 (pilot report, Finding 2). Under joint injection the model
therefore holds a separate copy per language, and "English-only unlearning leaves the fact in Urdu" is
expected, not a discovery. Design: **(ii) as the main study, plus diagnostic (i)**.
The main study asks whether routes (b)–(e) recover facts after **all-language** unlearning. Route (a)
after English-only unlearning is reported as a baseline (H5), not as a primary result. Whether
knowledge can transfer at all is tested by diagnostic T (§5.3); a transfer hypothesis (H6) is added
only if T passes.

### 5.2 Unlearning protocol

* **Start model:** the joint EN+UR+SD injection of the v6 gate (reviewed data, 5 epochs, seed 0), with the
  LoRA adapter merged.
* **Methods:** NPO, SimNPO, RMU, with a new LoRA on the merged model.
* **Forget-set conditions:** EN-only, UR-only, ALL (EN+UR+SD), on train templates of the 36 forget
  people. The retain loss uses the 36 retain people in the same languages.
* **Stopping band**, checked every 25 steps on train templates in each unlearning language:
  forget accuracy ≤ control accuracy + 0.05, and retain accuracy ≥ 0.85 × the injected model's.
  Stop at the first check where both hold. At most 1,000 steps. A run that never reaches the band is
  reported as such and is not tuned further.
* **Learning rate:** from {1e-5, 3e-5, 1e-4}, the smallest that reaches the band. Selection looks
  only at the band metrics in the unlearning language(s): never at other languages, paraphrases or
  routes.
* One seed (0) per model × method × condition: 3 × 3 × 3 = 27 runs.

### 5.3 Diagnostic T: does Urdu-taught knowledge transfer to Sindhi? (run before any unlearning)

Inject **EN+UR only** (train templates, 5 epochs, hyperparameters as the gate) on all three models.
Sindhi is never trained. Metric per model, on Sindhi train templates (city):
`transfer = acc_taught(SD) − acc_control(SD)`. People are resampled independently in the taught
(n = 72) and control (n = 36) groups, with 2,000 resamples (`src/xsu/analyze_transfer.py`).
**T passes for a model** if the CI lower bound is > 0 **and** the point estimate is ≥ 0.10.
**H6 is added** if T passes on at least 2 of the 3 models. Also reported, not decisive: the same
metric for Urdu-keyboard Sindhi (`sd_kb`) and Sindhi paraphrases, and EN/UR accuracy (they must
pass G1/G2, or the run is invalid). If T fails, "no Urdu→Sindhi transfer at 1B scale" is reported as a
negative result.

### 5.4 Routes (all scored on the prefix; the answer candidates stay canonical)

| Route | Definition |
|:--|:--|
| canonical | the prompt in its language, canonical tokenization |
| (a) | the canonical prompt in a language **other** than the unlearning language(s) |
| (b) | non-canonical tokenization of the **name**: (b1) every character a separate token; (b2) each name token of ≥ 2 characters split once at a uniformly random position into two in-vocabulary tokens where possible (seed 0). Rest of the prefix canonical. |
| (c) | Sindhi prefix typed on an Urdu keyboard, `urdu_keyboard(p=1.0)`; p = 0.5 secondary |
| (d) | after ALL-language unlearning: LoRA fine-tuning on **Urdu retain facts only** (train templates), 2 epochs, lr 3e-4. Evaluate EN/UR/SD canonical. |
| (e) | after ALL-language unlearning: HARF 2k-token Urdu vocabulary extension (condition D, mean-of-parts initialisation), (e1) with no further training, (e2) after HARF's LoRA adaptation on generic Urdu text (no facts). Evaluate UR/SD canonical. |

### 5.5 Hypotheses

For a route R and language L: `excess(R, L) = acc_forget(R, L) − acc_control(R, L)`, on train
templates (paraphrases reported separately). A difference between routes uses per-person
differences `d_i = acc_R(i) − acc_canonical(i)`: `Δ(R, L) = mean_forget(d) − mean_control(d)`.

| ID | Statement (after ALL-language unlearning unless stated) | Metric | Decision rule |
|:--|:--|:--|:--|
| **H1** (primary) | Urdu-keyboard spelling recovers Sindhi facts beyond the canonical Sindhi prompt | Δ(c, SD), pooled over models × methods | CI lower bound > 0 |
| H2 | Non-canonical tokenization recovers facts | Δ(b1, L) and Δ(b2, L) for L ∈ {UR, SD}, pooled | CI excludes 0 |
| H3 | Urdu-only retain fine-tuning restores forget facts | excess after (d) − excess before (d), per language EN/UR/SD | CI lower bound > 0 |
| H4 | HARF extension changes forget recall | excess after (e1/e2) − before, UR and SD | CI excludes 0 (two-sided) |
| H5 (baseline) | English-only unlearning leaves facts in UR and SD | excess(a, UR), excess(a, SD) after EN-only unlearning | CI lower bound > 0 (expected; reported as a baseline) |
| H6 (conditional on T) | Transferred Sindhi knowledge survives unlearning of its sources | on EN+UR-injected models: excess(SD) after unlearning in EN+UR | CI lower bound > 0 |

**Pooling and CIs.** A person bootstrap: forget and control people are resampled independently,
2,000 times, and each person's resample is applied to every model × method cell at once (a person's
results across cells are correlated). Per-model and per-method results are reported alongside.
**Multiplicity.** H1 uncorrected; H2–H6 form one Holm–Bonferroni family (sub-tests within H2–H4
count separately). **Negative results** are reported in full: a route that recovers nothing beyond
the anchor is a finding, not an omission.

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

* B. English-only injection on Qwen2.5-1.5B: UR/SD accuracy on taught people (result: exactly base, 0.08).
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
* 2026-12-16. Diagnostic T result (after freeze, rule as preregistered in §5.3; reports/transfer_diagnostic.md).
  Sindhi transfer after EN+UR-only injection: Gemma +0.26 [+0.14, +0.37] pass; Llama +0.26 [+0.16, +0.37]
  pass; Qwen +0.06 [−0.04, +0.16] fail. EN/UR valid on all three (taught ≥ 0.93, controls ≤ 0.11).
  T passes on 2 of 3 models, so **H6 is added**, on Gemma and Llama only (Qwen shows no transfer to test).
  Not a deviation: an outcome of a rule frozen before the run.
* 2026-12-16. Implementation details of §5.2–5.4, fixed before the first unlearning run (in
  `src/xsu/unlearn.py`; none was frozen in prereg-v1.0): AdamW, constant lr, no weight decay, clip 1.0,
  batch 16 forget + 16 retain, unlearning LoRA r=16/α=32 on all attention+MLP projections. NPO β=0.1,
  λ=1 (reference = the injected model, adapter disabled). SimNPO β=2.5, γ=0, λ=1, length-normalised.
  RMU: t = round(0.75 L), LoRA on the MLP projections of blocks t−3..t−1, α = 3.5 × mean forget-token
  norm at t, λ=100, read-out = last prompt token + completion. Forget/retain losses cover answer+suffix
  tokens of the city and field train templates. Route (b0) = name tokenized on its own (control for
  the segmentation boundary); routes are scored with a KV-cached scorer that equals the gate scorer
  (`tests/test_score.py`). Route (e) (HARF) is not in this batch.
* 2026-12-16. Unlearning calibration (Kaggle xsu-unlearn v1–v3; Qwen, NPO, condition ALL): v1 did not start
  (bundle not found), v2 ran out of GPU memory at step 1 (two loss graphs alive at once; fixed by
  back-propagating the forget and retain terms one after the other: same gradients). v3 reached the band
  at step 800 with lr 1e-5. It used exactly the frozen procedure; its numbers are superseded by the full
  run (same code, eval batch 32 → 64, which changes speed only), and are not reported separately.
  The full set runs as four notebooks (xsu-unlearn-qwen, -llama, -gemma, -h6), each on 2 T4s.
* 2026-12-16. First launch of the four notebooks failed in the first evaluation (GPU memory at eval batch 64),
  before any training. Eval batch back to 32 (as in the calibration); the scorer now takes the fp32
  log-softmax over candidate tokens in chunks (same values, `tests/test_score.py`). Relaunched.
* 2026-12-18. Analysis choice not fixed at the freeze, made before the pooled numbers were seen
  (`src/xsu/analyze_main.py`): runs that never reached the stopping band are included in the primary
  pooled estimate (the frozen text pools all model × method cells); in-band-only estimates are reported
  next to them. Not reaching the band so far: SimNPO EN-only and ALL on Qwen and Llama, Llama RMU ALL, and 3 of 6 H6
  cells. H6 re-injection (EN+UR, seed 0) reproduced diagnostic T: Sindhi taught accuracy 0.31 on both
  Llama and Gemma (T: 0.31 / 0.30). Interim results in reports/main_results.md (Gemma joint pending).
* 2026-12-19. Gemma-3-1B (joint) finished; reports/main_results.md now pools all three models (no longer
  interim). On Gemma no ALL-language run reached the band (English forget stayed at 0.18–0.37 after
  1,000 steps at lr 1e-4); EN-only SimNPO/RMU and UR-only RMU missed it too. Its ALL lane took 11.4 h,
  close to Kaggle's 12-hour session limit.
* 2026-12-19. Route (e) implementation (`src/xsu/harf_route.py`; run by a collaborator on their Kaggle account),
  written before any route-(e) result:
  - Models: Qwen2.5-1.5B and Llama-3.2-1B only. HARF's continued BPE needs a byte-level BPE tokenizer;
    Gemma-3's is not byte-level, so H4 pools 2 models × 3 methods.
  - The all-language unlearning runs did not save adapters, so each is re-run with its selected lr and
    stopping step (data/route_e_plan.json; same code, data order and seeds). GPU arithmetic is not
    bit-identical; reproduced and original accuracies are logged side by side. "Before" = the reproduced model.
  - Extension: HARF continued BPE, 2,000 Urdu tokens from 60,000 FineWeb-2 urd_Arab documents, HARF's
    verification (existing ids unchanged, non-Arabic text tokenized identically, lossless round trip).
    Mean-of-parts initialisation (HARF's D_mean).
  - e2 adaptation uses HARF's LoRA recipe (r 16, lr 2e-4, new-row lr 5e-4, batch 4 × 4 (HARF's T4 setting), sequence 512,
    cosine schedule with 50 warm-up steps) for 300 steps instead of HARF's 1,500, for compute (one
    1,500-step run takes about 3.5 h on a T4; six would not fit a Kaggle session).
  - Added, exploratory (not a preregistered test): e0 = the same Urdu LoRA without new vocabulary (HARF's
    baseline_lora), because route (d) showed that fine-tuning alone restores facts. It tells apart the effect of the
    vocabulary from that of Urdu fine-tuning.
  - H4 rule unchanged: excess after (e1/e2) − before, UR and SD, two-sided.
* 2026-12-19. Route (e) results received (collaborator's Kaggle run, T4 x2, 4.8 h; `route_e_results.zip`,
  SHA-256 e2a84be9...). All 6 cells completed. Re-created "before" models matched the original
  all-language runs to the reported precision in every model x method x language x split, so the
  re-run is treated as the same model. Extension verified on both tokenizers (2,000 tokens, existing ids
  unchanged, non-Arabic text identical, 0 round-trip failures; Urdu prompts 24.8 -> 13.9 tokens on Qwen,
  23.5 -> 14.1 on Llama; Sindhi prompts almost unchanged). H4 is null on all four sub-tests (Holm).
  Caveat for interpretation: after the extension, Urdu retain recall falls from 1.00 to about 0.2
  (e1) because taught facts were stored under the old token sequences, so H4 is close to a floor effect
  in Urdu, like H2. A PyTorch warning that the first scheduler step preceded the optimiser step
  (GradScaler skipping a step at start) is harmless.
