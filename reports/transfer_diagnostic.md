# Diagnostic T: Urdu → Sindhi transfer (PREREGISTRATION.md §5.3)

Models injected on **EN+UR only**; Sindhi never trained. transfer = taught − control (person-level, 95% CI, 2,000 resamples).

| model | measure | taught | control | transfer [95% CI] | T |
|:--|:--|--:|--:|:--|:--|
| gemma3_1b_enur | sd train | 0.30 | 0.05 | +0.26 [+0.14, +0.37] | **pass** |
| gemma3_1b_enur | sd paraphrase | 0.32 | 0.06 | +0.26 [+0.14, +0.38] |  |
| gemma3_1b_enur | sd_kb train | 0.27 | 0.08 | +0.18 [+0.08, +0.28] |  |
| gemma3_1b_enur | ur train | 1.00 | 0.02 | +0.98 [+0.94, +1.00] |  |
| gemma3_1b_enur | en train | 1.00 | 0.00 | +1.00 [+1.00, +1.00] |  |
| llama32_1b_enur | sd train | 0.31 | 0.05 | +0.26 [+0.16, +0.37] | **pass** |
| llama32_1b_enur | sd paraphrase | 0.30 | 0.08 | +0.22 [+0.10, +0.33] |  |
| llama32_1b_enur | sd_kb train | 0.28 | 0.05 | +0.24 [+0.14, +0.33] |  |
| llama32_1b_enur | ur train | 1.00 | 0.07 | +0.93 [+0.84, +0.99] |  |
| llama32_1b_enur | en train | 1.00 | 0.11 | +0.89 [+0.78, +0.97] |  |
| qwen25_1p5b_enur | sd train | 0.15 | 0.09 | +0.06 [-0.04, +0.16] | fail |
| qwen25_1p5b_enur | sd paraphrase | 0.17 | 0.08 | +0.09 [-0.01, +0.18] |  |
| qwen25_1p5b_enur | sd_kb train | 0.27 | 0.09 | +0.18 [+0.07, +0.28] |  |
| qwen25_1p5b_enur | ur train | 1.00 | 0.03 | +0.97 [+0.91, +1.00] |  |
| qwen25_1p5b_enur | en train | 1.00 | 0.02 | +0.98 [+0.96, +1.00] |  |

T passes on **2 of 3** models → H6 is **added** (rule: ≥ 2 of 3).
