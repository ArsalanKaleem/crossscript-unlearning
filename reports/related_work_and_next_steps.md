# Related work and next steps (2026-12-19)

Literature search run with the three-pass-research tools (arXiv, Semantic Scholar; OpenAlex hit its daily
limit). All references below were checked against live indexes.

## 1. What is already known

**Unrelated fine-tuning brings unlearned knowledge back. This is established; it is not our discovery.**

| Paper | What it shows | Relation to our study |
|:--|:--|:--|
| Hu et al., ICLR 2025, "Unlearning or Obfuscating? Jogging the memory of unlearned LLMs via benign relearning" (arXiv 2406.13356) | Relearning on small, loosely related public data (medical articles, Harry Potter wiki pages) reverses unlearning on WMDP, TOFU and Harry Potter | Same phenomenon as our H3 and e0, but English only |
| Łucki et al., TMLR 2025, "An adversarial perspective on machine unlearning for AI safety" (arXiv 2409.18025) | Fine-tuning on **10 unrelated examples** recovers most RMU-unlearned hazardous knowledge; removing activation directions also works | Explains why our RMU cells recover almost everything (+0.57 to +0.95) |
| Deeb & Roger 2024, "Do unlearning methods remove information from LM weights?" (arXiv 2410.08827) | Fine-tuning on some forget facts recovers 88% of others; facts **injected by fine-tuning** may make unlearning look more robust than pretraining knowledge | Our facts are injected, so our recovery rates are probably a lower bound |
| Wang et al., ICML 2025, "Invariance makes LLM unlearning resilient even to unanticipated downstream fine-tuning" (arXiv 2506.01339) | NPO and RMU are undone by unrelated tasks (math, sentiment, paraphrase); proposes ILU | Defence baseline we could add |
| Fan et al., ICML 2025, SAM-based unlearning (arXiv 2502.05374); Qian et al. 2025, Layered Unlearning (arXiv 2505.09500) | Defences against relearning | Possible defence arm |
| Yu et al. 2025, retrain equivalence is impossible in multi-stage training (arXiv 2510.16629) | Unlearning outcome depends on training order | Supports a retrain-from-scratch baseline in our design |
| Le-Khac et al. 2026, RECAP (arXiv 2612.27494) | Black-box probing recovers forgotten facts on TOFU and WMDP | Prompt-side counterpart to our routes (a)–(c) |

**Multilingual unlearning: known that unlearning in one language doesn't transfer.**

| Paper | What it shows |
|:--|:--|
| Choi et al., Findings of EMNLP 2024 (arXiv 2406.12354) | Unlearning in one language does not transfer; low-resource languages are an attack route |
| Lizzo & Heck 2026 (arXiv 2601.06675) | Translated TOFU in 7 language/script variants; most methods fail outside the training language; subspace projection works best |
| Shao et al. 2026, CLLPU (arXiv 2609.05976) | 10-language benchmark: forgetting is incomplete when it should be universal, and spreads when it should stay in one language |
| Qi et al., EMNLP 2023 (arXiv 2310.10378) | Facts edited in English reach only languages with high cross-lingual consistency |

## 2. What is new in our study

The search found no paper on **cross-lingual relearning**: unrelated fine-tuning in language X restoring
facts unlearned in language Y. That is the gap.

What we have that the papers above don't:
- **Never-taught control people.** Every number is anchored against invented people the model was never taught.
- **Low-resource, related languages.** Urdu and Sindhi share a script and much vocabulary, and are far from English.
- **Our own findings:**
  - Facts taught in English don't reach Urdu or Sindhi at all (separate copies per language).
  - Urdu-taught facts reach Sindhi, and that transferred knowledge is removed along with its sources (H6).
  - Generic Urdu web text restores **English** facts (e0: +0.41), and fine-tuning on Urdu facts about other people does too (H3).
  - Spelling, tokenization and vocabulary routes do nothing (H1, H2, H4), which is an honest set of nulls.

Implication for the paper: lead with "**cross-lingual** relearning", not "unrelated fine-tuning restores facts"
(Hu et al. and Łucki et al. already showed the latter). Experiment 2 below decides whether that claim holds.

## 3. The proposed roadmap, checked against what we have

| Roadmap item | Status here | Verdict |
|:--|:--|:--|
| 1. Dose-response | Not done | **Do.** It costs only evaluations: score checkpoints at 0, 25, 50, 100, 250 and 500 steps within one run |
| 2. Matched EN/UR/SD fine-tuning | Not done; we only have Urdu (H3, e0) | **Essential.** It decides whether the recovery is cross-lingual or language-independent. FineWeb-2 has Sindhi (`snd_Arab`); FineWeb has English |
| 3. Gold-standard retraining | Partly covered: never-taught controls go through the same fine-tuning | **Do.** It's cheap and reviewers expect it: inject only retain + control facts, then apply the same fine-tuning |
| 4. Retain tracking | **Already done** (every table has forget / retain / control) | Report it more prominently. Note the Qwen e0 drop in Urdu retain (1.00 → 0.14) |
| 5. Seeds | One seed | **Do:** 3 seeds for the recovery experiments |
| 6. Independent Urdu replication | Not done | **Do:** a different corpus (Urdu Wikipedia) and different seeds |
| Unlearning checkpoints | Not saved | Not a blocker: the route (e) re-run reproduced them **exactly**, so each can be re-created (5–40 min) |

Additions the roadmap doesn't mention:
- **Defence arm, optional:** one relearning-robust method (ILU or SAM) to test whether it also stops cross-lingual relearning.
- **Mechanism, cheap:** does recovery from Urdu text need the facts' Urdu copy? Test on models injected in English only, unlearned in English, then fine-tuned on Urdu text. If English facts still come back, the recovery is a generic reversal of suppression, not a route through the Urdu copy.

## 4. Proposed design: "relearning study" (needs a new preregistration, v2)

- **Models:** Qwen2.5-1.5B and Llama-3.2-1B (Gemma optional; its all-language runs never reached the band).
- **Starting points:** the all-language unlearned models (NPO, SimNPO, RMU), re-created as in route (e), plus two references: the injected model before unlearning, and a retain-only model (gold standard).
- **Fine-tuning data:** generic web text in English, Urdu or Sindhi, matched in number of tokens, using HARF's LoRA recipe (the e0 setting); plus Urdu Wikipedia as a second Urdu source.
- **Dose:** evaluate at 0, 25, 50, 100, 250 and 500 steps.
- **Seeds:** 3.
- **Measures:** forget, retain and control recall in EN/UR/SD; excess = forget − control; raw recall reported too.
- **Primary test:** does excess recovery depend on the fine-tuning language? A 3 × 3 matrix (fine-tuning language × evaluation language).
- **Compute:** roughly 2 models × 3 methods × 3 languages × 3 seeds = 54 runs of 500 steps (about 8–10 min each on a T4) plus evaluations. About 15–20 T4-hours in total, which fits in about 3 Kaggle notebooks on two GPUs.

## 5. Venue

Given the nulls and the low-resource angle, the best fits are ARR (ACL/EMNLP, findings-level), or a
multilingual-safety or low-resource workshop as a fallback. TMLR also suits a careful, preregistered empirical study.
