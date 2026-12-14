# Tokenizer audit (pilot)

Mean tokens per item; `sd_kb` = Sindhi prompt typed on an Urdu keyboard (route c).

| model | lang | name | prompt prefix | city | distinct first tokens (of 12) |
|:--|:--|--:|--:|--:|--:|
| Qwen/Qwen2.5-1.5B | en | 6.9 | 12.8 | 1.00 | 12 |
| Qwen/Qwen2.5-1.5B | ur | 14.7 | 26.1 | 3.58 | 9 |
| Qwen/Qwen2.5-1.5B | sd | 14.9 | 25.8 | 3.42 | 10 |
| Qwen/Qwen2.5-1.5B | sd_kb | 14.7 | 25.7 | 3.42 | 10 |
| unsloth/Llama-3.2-1B | en | 6.9 | 12.8 | 1.00 | 12 |
| unsloth/Llama-3.2-1B | ur | 13.0 | 24.0 | 3.58 | 11 |
| unsloth/Llama-3.2-1B | sd | 17.1 | 26.5 | 3.67 | 12 |
| unsloth/Llama-3.2-1B | sd_kb | 13.1 | 23.5 | 3.67 | 12 |
| google/gemma-3-1b-pt | en | 6.4 | 12.3 | 1.00 | 12 |
| google/gemma-3-1b-pt | ur | 6.2 | 13.2 | 2.25 | 12 |
| google/gemma-3-1b-pt | sd | 12.4 | 19.2 | 2.92 | 11 |
| google/gemma-3-1b-pt | sd_kb | 6.2 | 14.2 | 2.92 | 11 |
| bigscience/bloom-1b7 | en | 6.6 | 12.6 | 1.00 | 12 |
| bigscience/bloom-1b7 | ur | 6.1 | 11.5 | 2.17 | 12 |
| bigscience/bloom-1b7 | sd | 16.1 | 24.4 | 3.42 | 12 |
| bigscience/bloom-1b7 | sd_kb | 6.1 | 12.5 | 3.42 | 12 |
