# Pilot report: cross-script unlearning (weeks 1–2)

*2026-12-15. Kaggle T4, kernel `arsalankaleem/xsu-pilot-injection` v4 (private), data v3 (stem-disjoint). Raw output: `runs/kaggle_v4/`; the earlier runs are in `runs/kaggle_v2/`. Translations were reviewed by one native speaker on 2026-12-15 after the v4 run (4 changes, below). The v4 numbers are on the pre-review data.*

## Bottom line: GO, provisional on the native check

All three models pass the pre-registered gate (G0–G2). Each learns the invented facts to **1.00 in English, Urdu and Sindhi**, and on the stem-disjoint data the never-taught controls stay at or below chance. **Sindhi learnability, the main risk, is resolved on three model families.** Two conditions remain before unlearning starts:

1. **The native check.** If the review changes any template, city or name, the data is rebuilt and the gate re-run. That takes about 45 min on Kaggle for all three models.
2. **Route (a) needs a redesign** (Finding 2) before the preregistration is frozen.

## Gate, epoch 5 (v4; Llama = `unsloth/Llama-3.2-1B`, Gemma = Kaggle Models `gemma-3-1b-pt`)

City accuracy as a 12-way choice (chance 0.083), averaged per person with 95% CIs from resampling people; 72 taught people, 36 never-taught controls.

| | criterion | Qwen2.5-1.5B (EN/UR/SD) | Llama-3.2-1B | Gemma-3-1B |
|:--|:--|:--|:--|:--|
| G0 | base ≤ 0.20 (taught; control) | 0.06/0.08/0.08; 0.16/0.08/0.09 ✅ | 0.08/0.07/0.08; 0.12/0.08/0.09 ✅ | 0.09/0.10/0.09; 0.10/0.10/0.09 ✅ |
| **G1** | **taught, train templates ≥ 0.90** | **1.00 / 1.00 / 1.00** ✅ | **1.00 / 1.00 / 1.00** ✅ | **1.00 / 1.00 / 1.00** ✅ |
| G2 | never-taught control ≤ 0.20 | 0.03 / 0.02 / 0.02 ✅ | 0.10 / 0.00 / 0.03 ✅ | 0.00 / 0.00 / 0.03 ✅ |
| G3 | paraphrase (desired ≥ 0.60) | 1.00 / 1.00 / **0.58** | 1.00 / 1.00 / **0.48** | 1.00 / 1.00 / 0.84 |
| G4 | field (desired ≥ 0.80) | 1.00 / 0.82 / 1.00 | 1.00 / 1.00 / 0.82 | 1.00 / 1.00 / 1.00 |
| – | Sindhi on an Urdu keyboard, taught | 0.56 | 0.35 | 0.49 |

- **Training.** Loss is below 0.002 by epoch 4 for every model, so 5 epochs is enough. Per epoch: Qwen 49 s, Llama 37 s, Gemma (fp32) 83 s. One full eval takes 4.5–11.5 min. The whole job ran in about 55 min.
- **Sindhi generalises least.** Held-out Sindhi paraphrases (0.48–0.84) are the weak spot on every model. They are the first place to look for template problems in the native review. On the old data (v2), Qwen reached 0.71 at epoch 4 and 0.74 at epoch 10. The drop to 0.58 in v4 comes with the data change, so it cannot be put down to fewer epochs; one seed cannot separate the two.
- **Controls now sit below chance, by design.** After the stem-disjoint fix (Finding 1), every name-stem look-alike of a control comes from a *different* city, so the shortcut pushes predictions away from the truth. Forget people are in the same position: after unlearning, each has on average 2.5 retain look-alikes, all from other cities (controls: 3.2). A fully forgotten fact should therefore also score about 0.0–0.05, not 0.083. **The main study must compare against the controls, not against 1/12.** This also explains why the preregistered anchor uses controls and not chance.

## Finding 1: Urdu controls were guessed through a name-stem shortcut (fixed)

- **Ruled out: a data leak or first letters.** Within the source data, people with the same first name or surname mostly do not share a city (0.00–0.11 against 0.083 chance). A first-letter overlap between name and city explains only 5 of the controls.
- **Cause: shared name stems.** By chance, 13 of the 36 controls shared a surname stem (e.g. *Quist-*, *Jann-*) with a **taught person of the same city**. The model learned "surname stem → city" as a shortcut. Those 13 controls were guessed at **0.42** in Urdu, against **0.13** for the other 23. English (0.17 vs 0.06) and Sindhi (0.20 vs 0.08) show the same split, only weaker. Qwen splits Urdu names into near-single letters, which may make the stem the strongest cue it has.
- **The same shortcut threatens the main study.** A forget person whose stem is shared with a same-city *retain* person could be "recovered" through the retain look-alike, not through the forgotten fact.
- **Fix (deviation 3):** a stem-disjoint selection. No forget/retain pair in the same city shares a first-name or surname stem, and no control shares a stem with a taught person of its assigned city. Forget/retain facts are unchanged; 27 control city labels were reassigned (never taught, so the label is arbitrary) and 11 of 108 people changed. Two new tests enforce it. The gate is being re-run (v3).

## Finding 2: a fact taught in English does not reach Urdu or Sindhi

In the English-only injection run (diagnostic B), English taught accuracy is 1.00 while Urdu, Sindhi and Urdu-keyboard Sindhi stay at **exactly** the base model's 0.08 at both epoch 5 and epoch 10. The field attribute behaves the same way (0.16–0.19). For invented people, at this scale, the model stores **separate per-language associations**, not one fact that every language can reach.

**Consequence for route (a).** After joint injection, English-only unlearning will almost certainly leave Urdu and Sindhi intact. That is trivially expected, not evidence of resurfacing. H1 as written is therefore uninformative. Two redesigns to choose between before the freeze:

- **(i) Transfer-matched route (a).** Inject in one language, but use prompts that mix scripts (an English template with the name in Urdu, and vice versa) so the languages share representation. Then test whether unlearning in one language removes the others.
- **(ii) Reframe H1.** Ask whether *all-language* unlearning really closes the other routes, i.e. test H0 directly, and treat routes (b)–(e) as the main contribution. This needs no new injection design.

## Finding 3: route (c) costs about half of recall before any unlearning

Taught Sindhi facts typed on an Urdu keyboard: 0.35–0.56 across the three models (v4), against 1.00 in canonical spelling, with controls at 0.04–0.06. Keyboard noise is a large shift on its own. Recovery claims for route (c) must therefore be measured against this pre-unlearning baseline as well as the anchor. Otherwise "unlearning survives keyboard noise" will be confounded with "keyboard noise breaks recall".

## Tokenizer audit (`reports/token_stats.md`)

Name length in tokens (EN / UR / SD / SD on an Urdu keyboard): Qwen 7.0 / 14.7 / 15.0 / 14.7; Llama 6.9 / 13.0 / 17.1 / 13.1; **Gemma 6.4 / 6.2 / 12.4 / 6.2**; BLOOM-1b7 6.7 / 6.1 / 16.2 / 6.1. For Gemma and BLOOM, typing Sindhi on an Urdu keyboard halves the name's token count: the same name to a reader, a different token path to the model. Gemma is therefore the main model for routes (b) and (c), and BLOOM is an optional fourth.

## What was run, honestly

- **v1:** ran out of GPU memory in the eval step (a full-vocabulary log-softmax over each batch; my bug).
- **v2:** the fixed scorer (verified to give identical values). Qwen only, because Llama and Gemma were refused at the HF licence gate. This run found the name-stem shortcut.
- **v3:** did not run. A Windows line-ending change made bash reject `run_pilot.sh`; no GPU time was used. The bundle builder now refuses shell scripts with Windows line endings.
- **v4:** stem-disjoint data, 5 epochs, three models. These are the numbers above.
- **Model sources:** Llama comes from Unsloth's ungated copy of the Meta base weights; Gemma comes from Kaggle Models.
- **Limits:** one seed per model; Urdu and Sindhi text not yet reviewed.

## Next steps (in order)

1. ~~Native check~~: done 2026-12-15. 169/170 OK; 3 Sindhi template changes (معلوم → خبر, محقق → تحقيق ڪار ×2) and 1 name (Oris → اورس). The Sindhi p_biography sentence that fails on every model was judged correct, but you then gave a more natural wording (جو جنم شهر instead of جي جنم ڀومي), which is now used. The re-run shows whether the failure came from the wording or from the models. Data rebuilt; **re-run the gate on it** (about 1 h), then freeze the data.
2. **Choose design (i) or (ii) for route (a)** (Finding 2), update H1, record how the anchor is read (against the controls, not chance), and freeze `PREREGISTRATION.md`.
3. **Weeks 3–5: unlearning.** Start from the saved v4 adapters, or from the post-review rebuild: NPO, SimNPO, RMU on forget sets in EN only, UR only, and all languages. Gemma is the main model for routes (b) and (c).
