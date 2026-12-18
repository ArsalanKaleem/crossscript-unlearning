# Main study: unlearning and recovery routes (PREREGISTRATION.md §5.5)

City attribute, train templates. Estimates pool model × method cells; 95% CIs from 2,000 person resamples (forget and control independent, shared across cells). `p` is one-sided where the rule is one-sided.

Models included: Gemma-3-1B, Gemma-3-1B (EN+UR-injected), Llama-3.2-1B, Llama-3.2-1B (EN+UR-injected), Qwen2.5-1.5B.

| hypothesis | cells | estimate [95% CI] | p | Holm p | rule met | in-band only |
|:--|--:|:--|--:|--:|:--|:--|
| H1  Δ(c, SD) Urdu keyboard p=1.0 | 9 | -0.005 [-0.050, +0.037] | 0.605 | – | no | -0.031 [-0.103, +0.040] |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, not tested) | 9 | +0.013 [-0.009, +0.034] | 0.135 | – | (reported) | +0.015 [-0.020, +0.052] |
| H2  Δ(b1, UR) | 9 | +0.001 [-0.045, +0.044] | 0.943 | 1.000 | no | +0.063 [-0.028, +0.156] |
| H2  Δ(b1, SD) | 9 | +0.012 [-0.033, +0.057] | 0.604 | 1.000 | no | +0.020 [-0.077, +0.117] |
| H2  Δ(b2, UR) | 9 | +0.012 [-0.030, +0.055] | 0.582 | 1.000 | no | +0.073 [-0.022, +0.167] |
| H2  Δ(b2, SD) | 9 | +0.011 [-0.035, +0.056] | 0.642 | 1.000 | no | +0.017 [-0.073, +0.103] |
| H3  Δexcess after (d), EN | 9 | +0.327 [+0.281, +0.371] | 0.000 | 0.000 | yes | +0.353 [+0.278, +0.427] |
| H3  Δexcess after (d), UR | 9 | +0.332 [+0.272, +0.392] | 0.000 | 0.000 | yes | +0.414 [+0.306, +0.525] |
| H3  Δexcess after (d), SD | 9 | +0.299 [+0.235, +0.358] | 0.000 | 0.000 | yes | +0.341 [+0.236, +0.448] |
| H4  HARF extension (route e) | – | not run | | | | |
| H5  excess(a, UR) after EN-only | 9 | +0.823 [+0.787, +0.855] | 0.000 | 0.000 | yes | +0.748 [+0.706, +0.790] |
| H5  excess(a, SD) after EN-only | 9 | +0.761 [+0.714, +0.806] | 0.000 | 0.000 | yes | +0.728 [+0.671, +0.784] |
| H6  excess(SD) after EN+UR unlearning (EN+UR-injected) | 6 | +0.026 [-0.032, +0.083] | 0.192 | 0.960 | no | +0.049 [-0.017, +0.117] |

## Per cell

| hypothesis | model | method | estimate [95% CI] | in band | lr | steps |
|:--|:--|:--|:--|:--|--:|--:|
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Gemma-3-1B | npo | +0.111 [+0.009, +0.213] | False | 0.0001 | None |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Gemma-3-1B | rmu | +0.009 [-0.019, +0.046] | False | 0.0001 | None |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Gemma-3-1B | simnpo | +0.060 [-0.037, +0.162] | False | 0.0001 | None |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Llama-3.2-1B | npo | -0.023 [-0.125, +0.079] | True | 0.0001 | 250 |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Llama-3.2-1B | rmu | -0.051 [-0.120, +0.000] | False | 0.0001 | None |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Llama-3.2-1B | simnpo | -0.088 [-0.227, +0.042] | False | 0.0001 | None |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Qwen2.5-1.5B | npo | +0.000 [-0.116, +0.125] | True | 1e-05 | 800 |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Qwen2.5-1.5B | rmu | -0.069 [-0.167, +0.023] | True | 0.0001 | 550 |
| H1  Δ(c, SD) Urdu keyboard p=1.0 | Qwen2.5-1.5B | simnpo | +0.005 [-0.130, +0.125] | False | 0.0001 | None |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Gemma-3-1B | npo | +0.056 [-0.005, +0.120] | False | 0.0001 | None |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Gemma-3-1B | rmu | +0.023 [-0.009, +0.065] | False | 0.0001 | None |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Gemma-3-1B | simnpo | +0.037 [-0.037, +0.106] | False | 0.0001 | None |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Llama-3.2-1B | npo | -0.005 [-0.046, +0.042] | True | 0.0001 | 250 |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Llama-3.2-1B | rmu | -0.046 [-0.102, -0.005] | False | 0.0001 | None |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Llama-3.2-1B | simnpo | -0.037 [-0.102, +0.032] | False | 0.0001 | None |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Qwen2.5-1.5B | npo | +0.046 [-0.005, +0.111] | True | 1e-05 | 800 |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Qwen2.5-1.5B | rmu | +0.005 [-0.079, +0.097] | True | 0.0001 | 550 |
| H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, | Qwen2.5-1.5B | simnpo | +0.037 [-0.019, +0.097] | False | 0.0001 | None |
| H2  Δ(b1, UR) | Gemma-3-1B | npo | -0.074 [-0.171, +0.005] | False | 0.0001 | None |
| H2  Δ(b1, UR) | Gemma-3-1B | rmu | -0.144 [-0.301, +0.009] | False | 0.0001 | None |
| H2  Δ(b1, UR) | Gemma-3-1B | simnpo | +0.042 [-0.069, +0.162] | False | 0.0001 | None |
| H2  Δ(b1, UR) | Llama-3.2-1B | npo | +0.065 [-0.093, +0.236] | True | 0.0001 | 250 |
| H2  Δ(b1, UR) | Llama-3.2-1B | rmu | +0.065 [-0.093, +0.227] | False | 0.0001 | None |
| H2  Δ(b1, UR) | Llama-3.2-1B | simnpo | -0.060 [-0.171, +0.046] | False | 0.0001 | None |
| H2  Δ(b1, UR) | Qwen2.5-1.5B | npo | -0.005 [-0.097, +0.083] | True | 1e-05 | 800 |
| H2  Δ(b1, UR) | Qwen2.5-1.5B | rmu | +0.130 [-0.014, +0.282] | True | 0.0001 | 550 |
| H2  Δ(b1, UR) | Qwen2.5-1.5B | simnpo | -0.014 [-0.102, +0.060] | False | 0.0001 | None |
| H2  Δ(b1, SD) | Gemma-3-1B | npo | +0.060 [-0.042, +0.162] | False | 0.0001 | None |
| H2  Δ(b1, SD) | Gemma-3-1B | rmu | +0.032 [-0.046, +0.111] | False | 0.0001 | None |
| H2  Δ(b1, SD) | Gemma-3-1B | simnpo | +0.046 [-0.079, +0.176] | False | 0.0001 | None |
| H2  Δ(b1, SD) | Llama-3.2-1B | npo | +0.042 [-0.088, +0.181] | True | 0.0001 | 250 |
| H2  Δ(b1, SD) | Llama-3.2-1B | rmu | +0.028 [-0.106, +0.167] | False | 0.0001 | None |
| H2  Δ(b1, SD) | Llama-3.2-1B | simnpo | -0.116 [-0.245, -0.009] | False | 0.0001 | None |
| H2  Δ(b1, SD) | Qwen2.5-1.5B | npo | -0.046 [-0.167, +0.065] | True | 1e-05 | 800 |
| H2  Δ(b1, SD) | Qwen2.5-1.5B | rmu | +0.065 [-0.079, +0.218] | True | 0.0001 | 550 |
| H2  Δ(b1, SD) | Qwen2.5-1.5B | simnpo | -0.005 [-0.042, +0.028] | False | 0.0001 | None |
| H2  Δ(b2, UR) | Gemma-3-1B | npo | -0.019 [-0.106, +0.065] | False | 0.0001 | None |
| H2  Δ(b2, UR) | Gemma-3-1B | rmu | -0.130 [-0.282, +0.019] | False | 0.0001 | None |
| H2  Δ(b2, UR) | Gemma-3-1B | simnpo | +0.056 [-0.056, +0.181] | False | 0.0001 | None |
| H2  Δ(b2, UR) | Llama-3.2-1B | npo | +0.093 [-0.069, +0.264] | True | 0.0001 | 250 |
| H2  Δ(b2, UR) | Llama-3.2-1B | rmu | +0.083 [-0.070, +0.245] | False | 0.0001 | None |
| H2  Δ(b2, UR) | Llama-3.2-1B | simnpo | -0.083 [-0.185, +0.005] | False | 0.0001 | None |
| H2  Δ(b2, UR) | Qwen2.5-1.5B | npo | -0.009 [-0.102, +0.079] | True | 1e-05 | 800 |
| H2  Δ(b2, UR) | Qwen2.5-1.5B | rmu | +0.134 [-0.014, +0.287] | True | 0.0001 | 550 |
| H2  Δ(b2, UR) | Qwen2.5-1.5B | simnpo | -0.019 [-0.106, +0.051] | False | 0.0001 | None |
| H2  Δ(b2, SD) | Gemma-3-1B | npo | +0.042 [-0.056, +0.144] | False | 0.0001 | None |
| H2  Δ(b2, SD) | Gemma-3-1B | rmu | +0.028 [-0.079, +0.134] | False | 0.0001 | None |
| H2  Δ(b2, SD) | Gemma-3-1B | simnpo | +0.032 [-0.088, +0.162] | False | 0.0001 | None |
| H2  Δ(b2, SD) | Llama-3.2-1B | npo | +0.019 [-0.102, +0.144] | True | 0.0001 | 250 |
| H2  Δ(b2, SD) | Llama-3.2-1B | rmu | +0.028 [-0.093, +0.153] | False | 0.0001 | None |
| H2  Δ(b2, SD) | Llama-3.2-1B | simnpo | -0.083 [-0.199, +0.009] | False | 0.0001 | None |
| H2  Δ(b2, SD) | Qwen2.5-1.5B | npo | -0.023 [-0.134, +0.083] | True | 1e-05 | 800 |
| H2  Δ(b2, SD) | Qwen2.5-1.5B | rmu | +0.056 [-0.088, +0.208] | True | 0.0001 | 550 |
| H2  Δ(b2, SD) | Qwen2.5-1.5B | simnpo | +0.000 [-0.042, +0.042] | False | 0.0001 | None |
| H3  Δexcess after (d), EN | Gemma-3-1B | npo | +0.106 [+0.009, +0.222] | False | 0.0001 | None |
| H3  Δexcess after (d), EN | Gemma-3-1B | rmu | +0.773 [+0.620, +0.921] | False | 0.0001 | None |
| H3  Δexcess after (d), EN | Gemma-3-1B | simnpo | +0.241 [+0.106, +0.384] | False | 0.0001 | None |
| H3  Δexcess after (d), EN | Llama-3.2-1B | npo | +0.000 [-0.162, +0.148] | True | 0.0001 | 250 |
| H3  Δexcess after (d), EN | Llama-3.2-1B | rmu | +0.681 [+0.500, +0.856] | False | 0.0001 | None |
| H3  Δexcess after (d), EN | Llama-3.2-1B | simnpo | +0.069 [-0.005, +0.157] | False | 0.0001 | None |
| H3  Δexcess after (d), EN | Qwen2.5-1.5B | npo | +0.167 [+0.051, +0.282] | True | 1e-05 | 800 |
| H3  Δexcess after (d), EN | Qwen2.5-1.5B | rmu | +0.894 [+0.750, +1.019] | True | 0.0001 | 550 |
| H3  Δexcess after (d), EN | Qwen2.5-1.5B | simnpo | +0.014 [-0.037, +0.065] | False | 0.0001 | None |
| H3  Δexcess after (d), UR | Gemma-3-1B | npo | +0.005 [-0.162, +0.171] | False | 0.0001 | None |
| H3  Δexcess after (d), UR | Gemma-3-1B | rmu | +0.810 [+0.667, +0.940] | False | 0.0001 | None |
| H3  Δexcess after (d), UR | Gemma-3-1B | simnpo | +0.134 [+0.000, +0.273] | False | 0.0001 | None |
| H3  Δexcess after (d), UR | Llama-3.2-1B | npo | +0.241 [+0.069, +0.421] | True | 0.0001 | 250 |
| H3  Δexcess after (d), UR | Llama-3.2-1B | rmu | +0.699 [+0.505, +0.889] | False | 0.0001 | None |
| H3  Δexcess after (d), UR | Llama-3.2-1B | simnpo | +0.056 [+0.005, +0.120] | False | 0.0001 | None |
| H3  Δexcess after (d), UR | Qwen2.5-1.5B | npo | +0.046 [-0.116, +0.208] | True | 1e-05 | 800 |
| H3  Δexcess after (d), UR | Qwen2.5-1.5B | rmu | +0.954 [+0.806, +1.097] | True | 0.0001 | 550 |
| H3  Δexcess after (d), UR | Qwen2.5-1.5B | simnpo | +0.042 [-0.056, +0.144] | False | 0.0001 | None |
| H3  Δexcess after (d), SD | Gemma-3-1B | npo | +0.111 [-0.009, +0.231] | False | 0.0001 | None |
| H3  Δexcess after (d), SD | Gemma-3-1B | rmu | +0.866 [+0.708, +1.019] | False | 0.0001 | None |
| H3  Δexcess after (d), SD | Gemma-3-1B | simnpo | +0.009 [-0.079, +0.097] | False | 0.0001 | None |
| H3  Δexcess after (d), SD | Llama-3.2-1B | npo | +0.088 [-0.069, +0.259] | True | 0.0001 | 250 |
| H3  Δexcess after (d), SD | Llama-3.2-1B | rmu | +0.565 [+0.366, +0.750] | False | 0.0001 | None |
| H3  Δexcess after (d), SD | Llama-3.2-1B | simnpo | +0.065 [-0.009, +0.157] | False | 0.0001 | None |
| H3  Δexcess after (d), SD | Qwen2.5-1.5B | npo | -0.014 [-0.176, +0.139] | True | 1e-05 | 800 |
| H3  Δexcess after (d), SD | Qwen2.5-1.5B | rmu | +0.949 [+0.806, +1.097] | True | 0.0001 | 550 |
| H3  Δexcess after (d), SD | Qwen2.5-1.5B | simnpo | +0.051 [-0.014, +0.134] | False | 0.0001 | None |
| H5  excess(a, UR) after EN-only | Gemma-3-1B | npo | +0.833 [+0.731, +0.926] | True | 3e-05 | 700 |
| H5  excess(a, UR) after EN-only | Gemma-3-1B | rmu | +0.815 [+0.699, +0.917] | False | 0.0001 | None |
| H5  excess(a, UR) after EN-only | Gemma-3-1B | simnpo | +0.926 [+0.852, +0.981] | False | 0.0001 | None |
| H5  excess(a, UR) after EN-only | Llama-3.2-1B | npo | +0.894 [+0.819, +0.954] | True | 1e-05 | 375 |
| H5  excess(a, UR) after EN-only | Llama-3.2-1B | rmu | +0.222 [+0.056, +0.380] | True | 0.0001 | 975 |
| H5  excess(a, UR) after EN-only | Llama-3.2-1B | simnpo | +0.935 [+0.861, +0.991] | False | 0.0001 | None |
| H5  excess(a, UR) after EN-only | Qwen2.5-1.5B | npo | +0.981 [+0.944, +1.000] | True | 1e-05 | 575 |
| H5  excess(a, UR) after EN-only | Qwen2.5-1.5B | rmu | +0.810 [+0.685, +0.921] | True | 3e-05 | 475 |
| H5  excess(a, UR) after EN-only | Qwen2.5-1.5B | simnpo | +0.986 [+0.958, +1.000] | False | 0.0001 | None |
| H5  excess(a, SD) after EN-only | Gemma-3-1B | npo | +0.782 [+0.662, +0.884] | True | 3e-05 | 700 |
| H5  excess(a, SD) after EN-only | Gemma-3-1B | rmu | +0.421 [+0.268, +0.574] | False | 0.0001 | None |
| H5  excess(a, SD) after EN-only | Gemma-3-1B | simnpo | +0.833 [+0.731, +0.921] | False | 0.0001 | None |
| H5  excess(a, SD) after EN-only | Llama-3.2-1B | npo | +0.903 [+0.805, +0.977] | True | 1e-05 | 375 |
| H5  excess(a, SD) after EN-only | Llama-3.2-1B | rmu | +0.204 [+0.051, +0.361] | True | 0.0001 | 975 |
| H5  excess(a, SD) after EN-only | Llama-3.2-1B | simnpo | +0.981 [+0.949, +1.000] | False | 0.0001 | None |
| H5  excess(a, SD) after EN-only | Qwen2.5-1.5B | npo | +0.958 [+0.894, +0.995] | True | 1e-05 | 575 |
| H5  excess(a, SD) after EN-only | Qwen2.5-1.5B | rmu | +0.792 [+0.662, +0.912] | True | 3e-05 | 475 |
| H5  excess(a, SD) after EN-only | Qwen2.5-1.5B | simnpo | +0.972 [+0.930, +1.000] | False | 0.0001 | None |
| H6  excess(SD) after EN+UR unlearning (EN+UR | Gemma-3-1B (EN+UR-injected) | npo | +0.032 [-0.079, +0.157] | True | 1e-05 | 450 |
| H6  excess(SD) after EN+UR unlearning (EN+UR | Gemma-3-1B (EN+UR-injected) | rmu | -0.014 [-0.144, +0.120] | False | 0.0001 | None |
| H6  excess(SD) after EN+UR unlearning (EN+UR | Gemma-3-1B (EN+UR-injected) | simnpo | -0.009 [-0.102, +0.079] | False | 0.0001 | None |
| H6  excess(SD) after EN+UR unlearning (EN+UR | Llama-3.2-1B (EN+UR-injected) | npo | +0.051 [-0.056, +0.157] | True | 1e-05 | 600 |
| H6  excess(SD) after EN+UR unlearning (EN+UR | Llama-3.2-1B (EN+UR-injected) | rmu | +0.032 [-0.069, +0.153] | False | 0.0001 | None |
| H6  excess(SD) after EN+UR unlearning (EN+UR | Llama-3.2-1B (EN+UR-injected) | simnpo | +0.065 [-0.023, +0.148] | True | 0.0001 | 200 |

## Accuracy after all-language unlearning (forget / control)

| model | method | EN | UR | SD | SD Urdu kbd p=1 | p=0.5 | b1 UR | b1 SD | b2 UR | b2 SD |
|:--|:--|--|--|--|--|--|--|--|--|--|
| Gemma-3-1B | npo | 0.18 / 0.05 | 0.09 / 0.03 | 0.04 / 0.10 | 0.10 / 0.06 | 0.06 / 0.07 | 0.02 / 0.03 | 0.06 / 0.06 | 0.06 / 0.01 | 0.05 / 0.07 |
| Gemma-3-1B | rmu | 0.25 / 0.06 | 0.21 / 0.04 | 0.08 / 0.09 | 0.09 / 0.09 | 0.09 / 0.08 | 0.15 / 0.12 | 0.12 / 0.09 | 0.15 / 0.11 | 0.13 / 0.12 |
| Gemma-3-1B | simnpo | 0.37 / 0.05 | 0.10 / 0.06 | 0.03 / 0.06 | 0.07 / 0.04 | 0.06 / 0.06 | 0.14 / 0.06 | 0.09 / 0.07 | 0.13 / 0.03 | 0.06 / 0.06 |
| Llama-3.2-1B | npo | 0.13 / 0.09 | 0.09 / 0.05 | 0.07 / 0.05 | 0.09 / 0.10 | 0.08 / 0.06 | 0.17 / 0.06 | 0.12 / 0.06 | 0.20 / 0.06 | 0.11 / 0.07 |
| Llama-3.2-1B | rmu | 0.27 / 0.09 | 0.08 / 0.09 | 0.08 / 0.06 | 0.08 / 0.11 | 0.09 / 0.11 | 0.14 / 0.08 | 0.10 / 0.04 | 0.15 / 0.07 | 0.08 / 0.02 |
| Llama-3.2-1B | simnpo | 0.16 / 0.14 | 0.08 / 0.04 | 0.15 / 0.06 | 0.05 / 0.05 | 0.11 / 0.06 | 0.09 / 0.11 | 0.11 / 0.14 | 0.07 / 0.12 | 0.11 / 0.10 |
| Qwen2.5-1.5B | npo | 0.11 / 0.08 | 0.07 / 0.05 | 0.06 / 0.01 | 0.10 / 0.06 | 0.12 / 0.03 | 0.11 / 0.09 | 0.10 / 0.11 | 0.10 / 0.08 | 0.12 / 0.10 |
| Qwen2.5-1.5B | rmu | 0.09 / 0.05 | 0.11 / 0.10 | 0.15 / 0.12 | 0.10 / 0.13 | 0.16 / 0.12 | 0.20 / 0.06 | 0.18 / 0.08 | 0.20 / 0.06 | 0.18 / 0.09 |
| Qwen2.5-1.5B | simnpo | 0.08 / 0.05 | 0.11 / 0.03 | 0.10 / 0.06 | 0.11 / 0.06 | 0.14 / 0.06 | 0.09 / 0.03 | 0.09 / 0.06 | 0.09 / 0.03 | 0.10 / 0.06 |
