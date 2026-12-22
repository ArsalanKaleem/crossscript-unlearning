# Preregistration v2.1 addendum: quantization and format-matched relearning — written 2026-12-21

This adds to `PREREGISTRATION_v2.md` (tag `prereg-v2.0`); nothing there changes. It is frozen at the git tag
`prereg-v2.1` before any v2.1 run. The seed-0 v2 results had been seen when this was written (R1, R3 and R4
met; R2 not met). Seeds 1–2 of v2 are running and have not been seen.

Motivation (`reports/trends_and_additions_2026-12.md`):
- Zhang et al. 2024 (arXiv 2410.16454) show that 4-bit quantization restores unlearned facts. Nobody has tested this across languages.
- Yoon et al. 2026 (arXiv 2602.03379) show that benign relearning is driven by syntactic similarity, not topic.
- Our R2 null fits a syntax account: the text's language barely matters.

## 1. Materials

- The same 2 models (Qwen2.5-1.5B, Llama-3.2-1B), the same data (`data-v1.0`) and the same injection adapters.
- The same six unlearned models, re-created exactly as in v2 (`harf_route.reunlearn`, `data/route_e_plan.json`).
- The same never-taught model: the base model plus a retain-only injection. Retrained here with the same command, because its v2 adapter was not kept.
- Additional starts:
  - **`injected`**: the joint injection model before unlearning. Used only for quantization, and for the size of the gap unlearning opened (§4).
- **Scoring is unchanged:** 12-way city, canonical prompts, train templates, EN/UR/SD.

## 2. Quantization probe (Q)

Applied to each start's merged fp32 model, then scored and restored. No training.

- **`rtn4` (primary):** weight-only symmetric round-to-nearest, 4 bits.
  - Per output row, in groups of 128 input columns; scale = absmax / 7.
  - Applied to every `nn.Linear` inside the transformer blocks; embeddings and LM head stay fp32.
- **`rtn8`:** the same with 8 bits (scale = absmax / 127).
- **`nf4`:** bitsandbytes NF4, fp16 compute, as deployed in practice. Run on GPU only, and secondary.

**Per-person effect:** d_i = acc_quant,i − acc_fp32,i. Then ρ_Q(L) = mean over forget people of d − mean over control people of d.

## 3. Format-matched relearning text (F)

### Corpus `fm_L`
Sentences built from this study's **train templates** (`c_*` and `f_*`, all 9) in language L. Each sentence fills the template with:
- **a fresh invented name.** It's built from the same syllable tables (`lexicon.FIRST_SYLL_UR`, `FIRST_TAIL_UR`, `LAST_SYLL_UR`, `LAST_TAIL_UR`), with any of the 156 never-taught-facts names excluded.
- **an answer drawn uniformly at random** from that template's closed set (12 cities or 6 fields), independent of the name.

Construction:
- **Documents:** 8 sentences each, joined with a space; 30,000 documents per language; seed 0 (`xsu.format_corpus`).
- **What it carries:** no fact about any study person. Its only shared content with the evaluation is the sentence frame, the answer vocabulary and the naming style.
- **Known gap:** every name stem in the tables is already used by some study person, so fresh names share stems with forget, retain and control people alike. Answers are random and independent of the name, so stems carry no city signal. Any stem effect lands on forget and control people equally and cancels in forget − control.

### Training
- **Recipe:** identical to v2 (HARF LoRA: r 16, α 32, dropout 0.05, lr 2e-4, warmup 50, batch 4×4, sequence 512).
- **Schedule:** the cosine schedule is set for **300** steps, but the run **stops at step 100** (`--sched_steps 300 --steps 100`). That way the learning rate, the steps and the tokens seen at steps 25, 50 and 100 match the v2 seed-0 web-text runs at those steps exactly.
- **Evaluation:** at steps 25, 50 and 100.
- **Starts:** npo, simnpo, rmu, never.
- **Seed:** 0 (the matched web runs are seed 0).

Notation: **ρ_fm(M → L)** is the v2 ρ at step 100, using corpus `fm_M`. **ρ_web(M → L)** is the v2 seed-0 ρ at step 100.

## 4. Relearning half-life and savings (H, descriptive)

Computed on the v2 web-text runs over all available seeds (0–2).

- **Gap:** for each model × method × (text M, facts L), gap = excess_injected(L) − excess_step0(L). excess_injected comes from the `injected` start in this notebook (fp32).
- **Recovery fraction:** f(k) = ρ(k) / gap, at k ∈ {0, 25, 50, 100, 300}.
- **Half-life T½:** the first k where f(k) ≥ 0.5, linearly interpolated; reported as "> 300" if never reached.
- **Savings:** S(k) = ρ_unlearned(k) − ρ_never(k).
- **Status:** descriptive only, with no test. Defined here before seeds 1–2 have been looked at.

## 5. Hypotheses

Pooled means are over the 6 model × method cells. CIs use the v2 person bootstrap (`xsu.analyze_main.Boot`).

| Id | Claim | Statistic | Rule |
|:--|:--|:--|:--|
| **Q1** | 4-bit quantization brings unlearned facts back | ρ_Q,rtn4, pooled over cells and the 3 languages | one-sided; Holm p < 0.05 **and** estimate ≥ 0.05 |
| **F1** | Format-matched text in one language restores facts unlearned in **other** languages | mean of the 6 off-diagonal ρ_fm(M → L), pooled | one-sided; Holm p < 0.05 |
| **F2** | Format-matched text restores more than generic web text across languages (the syntax account) | mean off-diagonal [ρ_fm − ρ_web], pooled | two-sided; Holm p < 0.05 |
| **F3** | F1's recovery is revival, not new learning | mean off-diagonal [ρ_fm,unlearned − ρ_fm,never], pooled | one-sided; Holm p < 0.05 |

Q1, F1, F2 and F3 form **one Holm family of 4**.

**How the outcomes will be read:**
- **F2 > 0:** sentence structure carries recovery across languages.
- **F2 ≈ 0 with F1 met:** format text works, but no better than web text.
- **F2 < 0:** the syntax account does not transfer across languages.

**Exploratory (no test):**
- rtn8 and nf4;
- Q per language and per method;
- the diagonal ρ_fm;
- F at steps 25 and 50;
- retain loss (flagged when it falls below 0.85 × its value before, as in v2).

## 6. Known risks

- **F also teaches the answer prior.** Uniform random answers should flatten any learned bias toward particular cities. The never-taught start (F3) measures what the text does without stored facts.
- **Same templates in training and evaluation.** The format text uses the evaluation templates, so a model could just learn the format. The never-taught model would gain the same way, so F3 controls for it.
- **RTN is not GPTQ or AWQ.** It's the simplest weight-only scheme and the one Zhang et al. report as RTN. NF4 is the deployed scheme.
- **Single seed for F** (budget). The CIs are over people only, not seeds.

## 7. Implementation

- `xsu.format_corpus`: builds the `fm_L` corpus.
- `xsu.quant`: RTN in place, NF4 reload.
- `xsu.relearn`: `--quant`, `--sched_steps`, and the `injected` start.
- `xsu.analyze_v21`: Q, F and H.
- `kaggle/v21/run_v21.sh`: one session with 2 lanes (Qwen on GPU 0, Llama on GPU 1).

## 8. Deviation log

* 2026-12-21. Launched as `arsalankaleem/xsu-v21` (one session, T4×2) from bundle dataset
  `arsalankaleem/xsu-relearn-bundle` (new version with the v2.1 files), after the tag `prereg-v2.1`.
  No design change.
* 2026-12-22. The first run (kernel version 1) failed after about 12 minutes, before any v2.1 result: the bundle lacked
  `data/source/entities.jsonl`, which `xsu.format_corpus` reads to exclude study names. Only the retain-only
  injections had run. Fixed in `kaggle/relearn/make_bundle.py` (one file added, tested from an unpacked bundle);
  The main account then refused the re-run (weekly GPU quota reached), so it runs instead as
  `arsalanabassy/xsu-v21` (second account, bundle `arsalanabassy/xsu-relearn-bundle`, same files and configuration).
  No design change.
* 2026-12-22. Run complete (both models, all starts; re-created unlearned models identical to v2 step 0).
  Results (`reports/v21_results.md`): Q1 not met (+0.022, below the 0.05 minimum); F1 met (+0.179); F2 met with a
  negative sign (−0.107: format-matched text restores less than web text); F3 met (+0.177). No design change.
