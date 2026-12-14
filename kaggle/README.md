# Running the pilot on Kaggle (one T4)

Same workflow as `robust-unlearning/kaggle`: a private dataset holding the bundle, then one notebook cell.

1. `python kaggle/make_bundle.py` → `kaggle_bundle.zip`.
2. Upload it as a new **private** Dataset (Datasets → New Dataset).
3. New Notebook → Settings: **Accelerator GPU T4 x1**, **Internet On**. Add the dataset as input.
4. Llama-3.2-1B and Gemma-3-1B are gated. They are loaded from **Kaggle Models** (no HF token needed):
   accept the licences on kaggle.com/models/metaresearch/llama-3.2 and kaggle.com/models/google/gemma-3,
   then add both as inputs (Add Input → Models: Llama 3.2 / Transformers / 1b, Gemma 3 / Transformers /
   gemma-3-1b-pt). `kernel-metadata.json` does this for `kaggle kernels push`.
5. One code cell, then **Save Version → Save & Run All (Commit)**:

```
%%bash
set -euo pipefail
pip install -q -U "transformers>=4.51" peft
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*kaggle/run_pilot.sh' -print -quit)")")
rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle && cd /kaggle/working/bundle
export HF_TOKEN=$(python -c "from kaggle_secrets import UserSecretsClient as U; print(U().get_secret('HF_TOKEN'))" 2>/dev/null || true)
bash kaggle/run_pilot.sh
cd /kaggle/working && zip -qr results_pilot.zip out -x "out/*/adapter/*"
```

Download `results_pilot.zip` from the notebook output and unzip it into `runs/`. Adapters stay in the
notebook output (they are the starting models for weeks 3–5).
