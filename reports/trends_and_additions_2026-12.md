# Recent trends and cheap additions (searched 2026-12-21)

Searched arXiv with the three-pass-research tools: 8 queries covering unlearning surveys, cross-lingual
unlearning, relearning mechanisms, benign relearning, quantization, probes and script-swap attacks.
Every paper below came back from a live search; arXiv IDs are given. This adds to
`related_work_and_next_steps.md`.

## 1. New papers that matter for us

| Paper | What it shows | What it means for us |
|:--|:--|:--|
| **Xiang, Ohrimenko, Rubinstein, Frermann — ICML 2026** (2606.03291) | Unlearning in TOFU translated into 5 languages: transfer is strongest between languages that share a script or family; the shared latent space survives in early layers; **one steering vector recovers 50% (Qwen) and 90% (Gemma) of the facts, across languages** | The closest work to ours. **It has no relearning, so our cross-lingual relearning result is still new.** We must cite it, and we can reuse its steering attack (§3, item 4) |
| Farashah et al. 2026, *Multilingual Amnesia* (2601.05641) | Aya-8B, 10 languages: transfer is asymmetric; syntactic similarity predicts it best | Cite. They have no low-resource Perso-Arabic language and no relearning |
| Shao et al. 2026, CLLPU (2609.05976) | A benchmark for whether forgetting should spread across languages or stay in one | Cite; it sits next to XRelearn's leakage matrix |
| Lizzo & Heck 2026 (2601.06675) | Translated TOFU; subspace projection forgets across languages | Already in our notes |
| **Yoon et al. 2026, *Rethinking Benign Relearning*** (2602.03379) | **Benign relearning is driven by syntax, not topic.** Paraphrasing the forget queries into varied structures before unlearning suppresses it | **This could explain our R2 null:** the text's language doesn't matter if syntax and format drive recovery. It's also a cheap defence to test |
| **Zhou 2026, *Binding-Specific Relearning Savings*** (2610.22381) | In Qwen2.5-1.5B, a fact learned once comes back faster than a matched control fact (a "savings" design) | The same design as ours (learned vs never-taught, the same model); cite it as support for our design |
| Zhang et al. 2024, *Catastrophic Failure via Quantization* (2410.16454); Abitante et al. 2026 (2602.13151); QUAIL 2026 (2601.15538) | 4-bit quantization restores unlearned facts; LoRA unlearning survives quantization better | Not tested across languages. Cheap to add (item 1) |
| Pan & Wang 2026 (2603.00823) | Multi-turn self-correction recovers facts that look forgotten | Low priority |
| Catalan 2026, PK-Audit (2612.18595) | Gradient-free audit; uses a never-trained "retain90" control and a random-rotation control | Supports our gold-standard control; cite in the XRelearn tool section |
| Senapati et al. 2026 (2612.05682) | Writing an Indian-language request in another Indian alphabet flips safety judges | Supports the same-language, different-script angle of XRelearn v1.1 |
| Tran & Woo 2026 (2604.09391) | "Relearning convergence delay" as a metric | Close to our proposed relearning half-life; cite and compare |
| Liu & Niehues 2025 (2510.19546) | Fine-tuning on one language causes forgetting in others; scale ratio matters | Explains Qwen losing its kept Urdu and Sindhi facts during relearning |

**No recent survey covers cross-lingual relearning.** The closest overviews are CLLPU and Xiang et al.

## 2. Where the field is going (2025–26)

1. **"Suppression, not erasure" is now the consensus.** Steering, quantization, probes and relearning all recover facts. Our gold-standard control is what turns "it came back" into "it was stored".
2. **Multilingual unlearning has taken off in 2026.** But every paper uses translated TOFU in high- or mid-resource languages. None covers Urdu or Sindhi, invented people with native review, or relearning.
3. **The mechanism of relearning is the open question.** Proposed explanations: syntax (Yoon), shallow late-layer circuits (Qian; Xiang), flat-minimum geometry (Fan, SAM).
4. **Benchmarks are getting easier to run** (Easy Data Unlearning Bench 2602.16400, SUPREME 2606.00380), which fits the XRelearn audit-tool plan.

## 3. Cheap, high-value additions, ranked

All of these reuse the existing unlearned models (re-created in 5–40 min) and the existing scorer.

| # | Addition | Effort | Value | Why it's worth it |
|:--|:--|:--|:--|:--|
| 1 | **Relearning savings and half-life from the runs we already have** | **none: analysis only** | high | Steps to half recovery, unlearned vs never-taught, per language pair. Matches Zhou (2610.22381) and Tran & Woo (2604.09391), and gives XRelearn its headline metric |
| 2 | **4-bit quantization probe across languages** | **about 1 T4-hour** (evaluation only) | high | Quantize each unlearned model with bitsandbytes NF4, then score EN/UR/SD. It's the first cross-lingual quantization test. Our LoRA unlearning lets us test Abitante's claim directly |
| 3 | **Layer-wise logit lens or linear probe per language** | about 1–2 T4-hours, plus 1 day of code | high | Answers "where is the suppression" per language and gives the paper its mechanism figure. Directly comparable with Xiang's layer finding |
| 4 | **Cross-lingual steering vector** | about 2 T4-hours, plus 1–2 days of code | high | Take Xiang's attack, but compute the direction from English and apply it to Urdu and Sindhi. A non-gradient recovery route to set beside relearning |
| 5 | **Syntax-matched vs syntax-mismatched relearning text** | about 3 T4-hours | **very high** | Tests Yoon's syntax hypothesis across languages: relearn on biography-style sentences that use **no forget person**, vs generic web text, in each language. If biography-style text in Sindhi restores English facts, syntax crosses languages. **This is the best candidate for explaining our R2 null** |
| 6 | **Roman Urdu probe** (Urdu written in Latin letters) | small: about 30 min of evaluation, but needs native review of the templates | medium-high | It's how Urdu is actually typed online. A cheap first step toward the v1.1 different-script work. Needs your review of the Roman Urdu templates |
| 7 | Syntactic-diversification defence (Yoon) | about 4 T4-hours (re-unlearn using our existing paraphrase templates) | medium | A defence arm that's cheap because the paraphrases already exist (`p_question`, `p_biography`, …) |
| 8 | Multi-turn self-correction probe | about 1 hour | low | A different line of work; skip unless a reviewer asks |

### Suggested bundle

**Items 1 + 2 + 5** together are about 4–5 T4-hours: one notebook on one account, after seeds 1–2 finish.
- **Item 1** is free.
- **Item 2** is a fast, attention-grabbing result.
- **Item 5** turns the R2 null into a positive mechanism claim ("syntax, not language, drives cross-lingual relearning"). That's the strongest single upgrade to the paper.
- **Items 3 and 4** follow if there's time before submission. They give the mechanism figure.

### Preregistration

Items 2 and 5 are new confirmatory tests. They need a short **v2.1 addendum** frozen before they run, with the hypotheses, the decision rule and the corpus definitions. Item 1 is a descriptive analysis of runs we already have; mark it exploratory, or add it to the same addendum before seeds 1–2 are analysed.

## 4. Search log

The queries were run on arXiv on 2026-12-20 with the year filter ≥ 2024 or ≥ 2025:
- survey LLM unlearning robustness evaluation
- quantization recovers unlearned knowledge
- linear probe residual knowledge after unlearning
- multilingual unlearning low-resource benchmark
- why relearning works (mechanism)
- cross-lingual unlearning language transfer
- transliteration/romanization attack low-resource script
- benign fine-tuning restores unlearned knowledge

**Not yet checked:** ACL Anthology and OpenReview proceedings directly (venue status of the 2026 preprints is unverified, except Xiang et al., which OpenAlex lists as ICML).
