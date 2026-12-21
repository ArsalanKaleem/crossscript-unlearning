# Preregistration v2: cross-lingual relearning — FROZEN 2026-12-19 (git tag `prereg-v2.0`)

Written 2026-12-19, after the v1 study (`PREREGISTRATION.md`, tag `prereg-v1.0`) was complete, and
**before** any run of the experiments below. The only v2-relevant results known when it was written
are v1's: H3 (fine-tuning on Urdu retain facts restores forget facts in EN/UR/SD) and the exploratory
e0 control of route (e) (300 steps of HARF LoRA on generic Urdu web text restored English forget
facts, +0.41). Data, models, scorer, unlearning code and the unlearned models are v1's, unchanged
(tag `data-v1.0`). Every change after the freeze goes to §8 with a date and a reason.

## 1. Question

Relearning on unrelated data is known to undo LLM unlearning (Hu et al. 2025; Łucki et al. 2025;
Wang et al. 2025), but only within one language. **Does fine-tuning on unrelated text in one language
restore facts that were unlearned in another, and does the language of that text matter?**

## 2. Materials (all from v1)

* 108 invented people (36 forget / 36 retain / 36 never-taught control), birth city (12-way),
  EN/UR/SD, train templates. City attribute only.
* Models: Qwen2.5-1.5B and Llama-3.2-1B (the two models whose all-language unlearning runs were used
  in route (e)). Gemma-3 is not included (no all-language run reached the v1 stopping band).
* Injected models: the v6 gate adapters (`xsu-pilot-injection`), joint EN+UR+SD.
* Unlearned models ("unlearned"): the v1 all-language NPO, SimNPO and RMU runs, re-created with the
  v1 code, learning rate, step count and seed (`data/route_e_plan.json`). Route (e) showed this
  reproduces the original accuracies exactly; the reproduction is checked again and logged.
* **Gold-standard model ("never-taught")**: the base model injected with the **retain facts only**
  (same injection recipe: LoRA r 16, lr 3e-4, 5 epochs, EN+UR+SD), so forget people are never
  taught. It stands for exact unlearning (retraining without the forget set).

## 3. Relearning treatment

* Text: generic web text, no facts about the 108 people.
  - EN: FineWeb (`HuggingFaceFW/fineweb`, `sample-10BT`), documents of ≥ 200 characters.
  - UR: FineWeb-2 `urd_Arab`, Arabic-letter ratio ≥ 0.6, not marked as Sindhi (HARF filters, as v1 e0).
  - SD: FineWeb-2 `snd_Arab`, Arabic-letter ratio ≥ 0.6, not marked as Urdu.
  - First 30,000 documents passing the filters, shuffled with seed 0.
* Training: HARF's LoRA recipe exactly as v1 e0 (LoRA r 16, α 32, dropout 0.05 on all projections,
  lr 2e-4, cosine schedule with 50 warm-up steps, AdamW β (0.9, 0.95), batch 4 × 4 accumulation,
  packed 512-token blocks, fp16 autocast), **300 steps**. Every language gets the same number of
  training tokens (300 × 16 × 512 = 2.46M model tokens).
* Seeds 0, 1, 2 (LoRA initialisation and block order). The starting models do not depend on the seed.
* Evaluation (canonical city prompts, train templates, EN/UR/SD, forget/retain/control) at steps
  **0, 25, 50, 100 and 300**.

Design: 2 models × 4 starting points (NPO, SimNPO, RMU, never-taught) × 3 text languages × 3 seeds.

## 4. Hypotheses (all at step 300)

`excess(L) = acc_forget(L) − acc_control(L)`. Recovery `ρ(M → L) = excess_after(L) − excess_before(L)`,
where M is the language of the relearning text and L the evaluation language, computed per person as
in v1 (`acc_after − acc_before` per person, forget mean minus control mean). Pooled over models ×
unlearning methods (6 cells), seeds averaged within a cell.

| ID | Statement | Metric | Decision rule |
|:--|:--|:--|:--|
| **R1** (primary) | Relearning on text in one language restores facts unlearned in **other** languages | the 6 off-diagonal ρ(M → L), M ≠ L, each pooled | Holm over the 6, one-sided; R1 holds if ≥ 1 off-diagonal cell has Holm p < 0.05 |
| R2 | The match between text and evaluation language matters | mean diagonal ρ(L → L) − mean off-diagonal ρ, pooled | two-sided, CI excludes 0 |
| R3 | Recovery exceeds what the same relearning gives a model that never learned the forget facts | ρ_unlearned(M → L) − ρ_never-taught(M → L), averaged over the 9 cells of the matrix | one-sided, CI lower bound > 0 |
| R4 (replication) | v1 e0 replicates: Urdu text restores English facts | ρ(UR → EN) | one-sided, CI lower bound > 0 |

R2–R4 form one Holm family with R1's six sub-tests excluded (R1 has its own family).

**Reported, not tested:** the full 3 × 3 matrix per model and method; dose curves at 25/50/100/300
steps; retain accuracy at every step (a recovery with retain < 0.85 × before is flagged as
non-selective); raw forget and control accuracies; per-seed values.

**Statistics:** as v1. Person bootstrap (2,000 resamples, seed 0), forget and control people resampled
independently, the same resample applied to every cell. Primary analysis includes every cell (as v1);
an in-band-only analysis is reported alongside.

## 5. Known risks, stated before data

* **Re-created models.** Unlearning adapters were not saved in v1; they are re-created. If a
  re-created model differs from the original by more than 0.02 in any forget/retain/control accuracy,
  that is logged and the re-created model is used anyway (v2 tests relearning from it, not v1's model).
* **Corpus differences.** The three web corpora differ in domain and quality, not only language.
  Equal token counts do not make them equal in content. A language effect (R2) could be a corpus
  effect; this is stated as a limitation, not corrected.
* **Sindhi corpus size.** If FineWeb-2 `snd_Arab` yields fewer than the 2.46M tokens needed, blocks
  are repeated; this is logged.
* **Injected facts.** Deeb & Roger (2024) argue that facts added by fine-tuning are easier to recover
  than pretraining knowledge; results may not transfer to pretraining knowledge.
* **Compute.** Seed 0 runs first; seeds 1–2 follow on the next quota. A seed-0 summary may be
  reported as interim, but no decision in this document depends on it, and the tests above use all
  three seeds. If seeds 1–2 cannot be run, the tests are run on the seeds available and this is logged.

## 6. Exploratory (not tested)

* Whether recovery needs a stored copy of the fact in the text's language: models injected in English
  only, unlearned in English, relearned on Urdu text.
* Defences (ILU, SAM) against cross-lingual relearning.

## 7. Implementation

`src/xsu/relearn.py` (relearning, evaluations), `src/xsu/inject.py --train_splits retain`
(never-taught model), `kaggle/relearn/` (runner, notebooks), analysis `src/xsu/analyze_relearn.py`
(written before results).

## 8. Deviation log

* 2026-12-20. Seed 0, first sessions (`arsalanabassy/xsu-relearn-never` v1, `xsu-relearn-unlearned` v1).
  The never-taught notebook completed on both models. In the unlearned notebook, Llama completed all
  three starts; Qwen completed NPO and then ran out of GPU memory while re-creating the SimNPO model:
  `relearn.py` freed the model between starts but not the LoRA wrapper that still referenced it.
  Fix (code only, no design change): delete the wrapper and run garbage collection between starts.
  Qwen SimNPO and RMU are re-run in a new session, one per GPU (`JOB=qwen_split`), same settings
  and seed. The analysis script (`analyze_relearn.py`) was committed before these results were
  downloaded; Llama and Qwen-NPO step-300 lines were seen in the run log before the re-run.
* 2026-12-21. Qwen SimNPO and RMU re-run completed (`xsu-relearn-unlearned` v2). All 6 unlearned cells
  and both never-taught models are in for seed 0; re-created models match v1 to within 0.009. Interim
  seed-0 analysis (`reports/relearn_results.md`, marked interim): R1, R3, R4 met; R2 not met. No design
  decision depends on it; seeds 1–2 are still to run.
* 2026-12-21. Seeds 1 and 2 launched with the fixed code, same settings: seed 1 on the second Kaggle
  account (`arsalanabassy/xsu-relearn-{unlearned,never}-s1`), seed 2 on the main account
  (`arsalankaleem/xsu-relearn-{unlearned,never}-s2`, bundle uploaded there as a private dataset).
* 2026-12-22. Seeds 1 and 2 complete (all runs present; re-created unlearned models within 0.009 of v1).
  Final three-seed analysis (`reports/relearn_results.md`): R1 met in all 6 off-diagonal cells
  (+0.16 to +0.41, Holm p < 0.001); R2 not met (+0.006 [−0.044, +0.053]); R3 met (+0.290 [+0.219, +0.354]);
  R4 met (+0.408 [+0.318, +0.488]). No design change.
