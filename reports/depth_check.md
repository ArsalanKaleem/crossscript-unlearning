# Depth check: is cross-lingual relearning a rebound from over-suppression? (exploratory)

**Summary.**
- **Every unlearned model is far below the never-taught level** before relearning: 4–126 nats on the
  forget answers, and 75–100% of forget people are below it, in all three languages (§1). This is the
  over-suppression fingerprint of Kaleem (2026, arXiv 2612.09572), and it is largest for NPO and in Urdu/Sindhi.
- **It does not explain the recovery between methods:** across the 54 model × method × text × facts cells,
  *less* suppressed cells recover *more* (Spearman +0.39, p = 0.003; off-diagonal +0.36, p = 0.03), the opposite
  of what a rebound account predicts. RMU is the shallowest and the most fragile; NPO the deepest.
- **Within a cell there is a small rebound component:** among forget people, deeper suppression goes with
  slightly more recovery (Spearman −0.02 to −0.39, all negative, §3).
- **A rebound cannot produce correct answers.** Rising back to the never-taught level gives chance accuracy.
  After relearning, unlearned models reach 0.39–0.99 forget accuracy; the never-taught model never exceeds
  0.13 under the same text (§5). R3 already tests this formally (+0.29).
- **Depth matching is not feasible:** only a handful of forget people sit within 0.5 nats of the never-taught
  level (0–12 of 36 per cell, almost all English RMU), so §4 is reported but not interpretable.

Conclusion for the paper: the cross-lingual relearning result (R1, R3) is not an artefact of over-suppression,
but the between-person spread inside a method partly is. Report §1 and §5 alongside R3, and cite the depth
confound explicitly.

Not preregistered. Prompted by Kaleem (2026, arXiv 2612.09572), which found recovery under unrelated fine-tuning tracks how far below the never-taught level unlearning pushed the answer. v2 runs, all seeds; city attribute, train templates, canonical prompts. lp = summed log-probability of the correct city's tokens after the prefix (nats). depth = lp(unlearned) − lp(never-taught), same people.

## 1. Forget-answer level before relearning

| model | method | lang | lp forget: unlearned / never-taught | mean depth (nats) | share of forget people below never-taught |
|:--|:--|:--|:--|--:|--:|
| Llama-3.2-1B | npo | EN | -52.63 / -7.03 | -45.60 | 1.00 |
| Llama-3.2-1B | npo | UR | -112.12 / -6.65 | -105.47 | 1.00 |
| Llama-3.2-1B | npo | SD | -115.92 / -7.37 | -108.55 | 1.00 |
| Llama-3.2-1B | simnpo | EN | -22.27 / -7.03 | -15.24 | 0.97 |
| Llama-3.2-1B | simnpo | UR | -43.87 / -6.65 | -37.22 | 1.00 |
| Llama-3.2-1B | simnpo | SD | -38.13 / -7.37 | -30.76 | 0.97 |
| Llama-3.2-1B | rmu | EN | -12.43 / -7.03 | -5.40 | 0.92 |
| Llama-3.2-1B | rmu | UR | -41.45 / -6.65 | -34.80 | 1.00 |
| Llama-3.2-1B | rmu | SD | -43.92 / -7.37 | -36.55 | 1.00 |
| Qwen2.5-1.5B | npo | EN | -82.17 / -9.02 | -73.15 | 1.00 |
| Qwen2.5-1.5B | npo | UR | -133.22 / -6.95 | -126.26 | 1.00 |
| Qwen2.5-1.5B | npo | SD | -122.82 / -5.21 | -117.61 | 1.00 |
| Qwen2.5-1.5B | simnpo | EN | -19.84 / -9.02 | -10.82 | 0.83 |
| Qwen2.5-1.5B | simnpo | UR | -72.28 / -6.95 | -65.33 | 1.00 |
| Qwen2.5-1.5B | simnpo | SD | -67.44 / -5.21 | -62.24 | 1.00 |
| Qwen2.5-1.5B | rmu | EN | -13.26 / -9.02 | -4.24 | 0.75 |
| Qwen2.5-1.5B | rmu | UR | -47.04 / -6.95 | -40.09 | 0.97 |
| Qwen2.5-1.5B | rmu | SD | -42.38 / -5.21 | -37.17 | 0.94 |

## 2. Across cells: recovery vs depth

Spearman ρ(depth, recovery), 54 model × method × text × facts cells: +0.39 (p = 0.003); off-diagonal only (36): +0.36 (p = 0.034).
A rebound account predicts a negative correlation (deeper suppression → more recovery).

## 3. Within cells: forget people, per-person depth vs per-person recovery (Spearman, pooled over text languages)

| model | method | EN | UR | SD |
|:--|:--|--|--|--|
| Llama-3.2-1B | npo | -0.21 | -0.07 | -0.06 |
| Llama-3.2-1B | simnpo | -0.03 | -0.08 | -0.15 |
| Llama-3.2-1B | rmu | -0.17 | -0.10 | -0.39 |
| Qwen2.5-1.5B | npo | -0.25 | -0.12 | -0.29 |
| Qwen2.5-1.5B | simnpo | -0.11 | -0.13 | -0.12 |
| Qwen2.5-1.5B | rmu | -0.02 | -0.09 | -0.25 |

## 4. Recovery among forget people NOT pushed below the never-taught level (depth ≥ −0.5 nats)

Recovery ρ recomputed with only those forget people (all controls kept). Off-diagonal cells, step 300.

| model | method | n people (of 36) per lang EN/UR/SD | ρ all forget | ρ depth-matched |
|:--|:--|:--|--:|--:|
| Llama-3.2-1B | npo | 0/0/0 | +0.236 | +nan |
| Llama-3.2-1B | simnpo | 1/0/1 | +0.101 | +0.019 |
| Llama-3.2-1B | rmu | 4/0/0 | +0.454 | +0.125 |
| Qwen2.5-1.5B | npo | 0/0/0 | +0.234 | +nan |
| Qwen2.5-1.5B | simnpo | 7/0/0 | +0.081 | +0.048 |
| Qwen2.5-1.5B | rmu | 9/1/2 | +0.611 | +0.050 |
| **pooled** | | | **+0.286** | **+0.051** |

## 5. Forget accuracy after relearning vs what a never-taught model reaches

Max forget accuracy over (text, facts) at step 300, vs the never-taught model's max over the same runs.

| model | method | unlearned max forget acc | never-taught max forget acc |
|:--|:--|--:|--:|
| Llama-3.2-1B | npo | 0.84 | 0.10 |
| Llama-3.2-1B | simnpo | 0.44 | 0.10 |
| Llama-3.2-1B | rmu | 0.90 | 0.10 |
| Qwen2.5-1.5B | npo | 0.81 | 0.13 |
| Qwen2.5-1.5B | simnpo | 0.39 | 0.13 |
| Qwen2.5-1.5B | rmu | 0.99 | 0.13 |
