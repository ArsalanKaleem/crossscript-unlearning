# Route (e): HARF vocabulary extension after unlearning — how to run

Thank you for running this. It takes **about 5–6 hours** on a free Kaggle GPU and needs no logins or model licences.

## What you need

* `route_e_bundle.zip` (about 115 MB) and `route_e_notebook.ipynb`, both from the project owner.
* A Kaggle account with phone verification (needed for GPU and internet).

## Steps

1. **Upload the bundle as a private dataset.** On kaggle.com: *Datasets → New Dataset*, drop in
   `route_e_bundle.zip`, give it any name (for example `route-e-bundle`), keep it **Private**, *Create*.
   Kaggle may unpack the zip; the notebook works either way.
2. **Import the notebook.** *Code → New Notebook → File → Import Notebook*, choose `route_e_notebook.ipynb`.
3. **Attach the dataset.** In the notebook's right panel: *Input → Add Input*, search for your dataset, *Add*.
4. **Settings** (right panel, *Session options*):
   * *Accelerator*: **GPU T4 x2** (both GPUs are used: one model on each).
   * *Internet*: **On** (it downloads Qwen2.5-1.5B, Llama-3.2-1B and a public Urdu text sample, FineWeb-2).
5. **Run it as a background job:** *Save Version → Save & Run All (Commit)*. You can close the browser;
   it keeps running. Don't use interactive mode for this: it stops when the browser closes.
6. **When it finishes** (status *Complete*, about 5–6 hours), open the version, go to *Output*, and
   download **`route_e_results.zip`**. Send that file to the project owner. It holds only scores and logs (a few MB).

## If something goes wrong

* The notebook prints `BUNDLE NOT FOUND` → the dataset is not attached (step 3).
* An error mentioning the internet or `huggingface.co` → Internet is off (step 4).
* `CUDA out of memory` or a crash → send the log (*Output → route_e_out/*.log*, or the notebook log) to the project owner.
* Kaggle's limit is 12 hours per run; this job is expected to need about half of that.

Nothing here publishes anything: the dataset and notebook stay private to your account.
