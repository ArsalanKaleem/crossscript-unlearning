"""v2: cross-lingual relearning (PREREGISTRATION_v2.md).

    python -m xsu.relearn --model Qwen/Qwen2.5-1.5B --tag qwen25_1p5b --adapter <injection adapter> \
        --starts npo,simnpo,rmu --corpus_dir <dir with corpus_en/ur/sd.jsonl> --out out/qwen25_1p5b

Starting points: an all-language unlearned model (npo/simnpo/rmu, re-created exactly as route (e) did),
or `never` = the base model with a retain-only injection adapter (`--never_adapter`),
or `injected` = the joint injection model (v2.1: quantization and gap only, no relearning).
v2.1 (PREREGISTRATION_v2.1.md): `--quant rtn4,rtn8,nf4` scores each start after quantization (rows_<start>_q-<kind>);
`--sched_steps` sets the cosine length independently of `--steps`; text languages may be `fm_en` etc.
From each start, for each text language: HARF's LoRA recipe on generic web text (v1 e0 setting),
`--steps` steps, evaluated (canonical city prompts, train templates, EN/UR/SD) at --eval_at steps.
Step 0 is evaluated once per start. Rows: rows_<start>_step0.jsonl, rows_<start>_<lang>_s<seed>_step<k>.jsonl.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from xsu import score as S
from xsu.harf_route import brief, canon_items, evaluate, harf_adapt, reunlearn
from xsu.inject import DATA, read_jsonl
from xsu.unlearn import summary

DEV = S.DEV


def load_corpus_lang(lang: str, n_docs: int, seed: int = 0):
    """Generic web text, FineWeb (en) or FineWeb-2 (ur, sd), filtered as PREREGISTRATION_v2 §3."""
    from datasets import load_dataset
    from harf.text.normalize import arabic_letter_ratio, looks_like_other_language
    if lang == "en":
        ds = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)
        ok = lambda t: len(t) >= 200
    else:
        cfg = {"ur": "urd_Arab", "sd": "snd_Arab"}[lang]
        ds = load_dataset("HuggingFaceFW/fineweb-2", cfg, split="train", streaming=True)
        ok = lambda t: len(t) >= 20 and arabic_letter_ratio(t) >= 0.6 and not looks_like_other_language(t, lang)
    texts, seen = [], 0
    for row in ds:
        seen += 1
        if ok(row["text"]):
            texts.append(row["text"])
            if len(texts) >= n_docs:
                break
    random.Random(seed).shuffle(texts)
    return texts, seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="key in data/route_e_plan.json")
    ap.add_argument("--adapter", required=True, help="joint injection LoRA (v6 gate)")
    ap.add_argument("--never_adapter", default=None, help="retain-only injection LoRA (start 'never')")
    ap.add_argument("--starts", default="npo,simnpo,rmu")
    ap.add_argument("--langs", default="en,ur,sd")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval_at", default="25,50,100,300")
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: entities per split")
    ap.add_argument("--max_unlearn_steps", type=int, default=0, help="smoke test")
    ap.add_argument("--quant", default="", help="v2.1: comma list of rtn4,rtn8,nf4")
    ap.add_argument("--sched_steps", type=int, default=0, help="v2.1: cosine schedule length (default = --steps)")
    a = ap.parse_args(argv)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    amp = DEV == "cuda" and not a.no_amp
    lm = json.load(open(DATA / "label_map.json", encoding="utf8"))
    plan = json.load(open(DATA.parent / "route_e_plan.json"))[a.tag]
    train = read_jsonl(DATA / "train_injection.jsonl")
    ev_city = [r for r in read_jsonl(DATA / "eval_city.jsonl") if r["kind"] == "train"]
    if a.limit:
        keep = set()
        for s in ("forget", "retain", "control"):
            keep |= set(sorted({r["entity_id"] for r in ev_city if r["split"] == s})[:a.limit])
        train, ev_city = ([r for r in x if r["entity_id"] in keep] for x in (train, ev_city))
    eval_at = sorted(int(x) for x in a.eval_at.split(","))
    assert eval_at[-1] == a.steps
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    items = canon_items(tok, ev_city, [])
    langs = [l for l in a.langs.split(",") if l]
    texts = {l: [json.loads(x)["text"] for x in open(Path(a.corpus_dir) / f"corpus_{l}.jsonl", encoding="utf8")]
             for l in langs}
    results = {"args": vars(a), "corpus_docs": {l: len(t) for l, t in texts.items()}, "starts": {}}
    res_path = out / "results.json"
    if res_path.exists():                                   # resume after a crash: keep finished cells
        results["starts"] = json.load(open(res_path)).get("starts", {})

    def save():
        json.dump(results, open(res_path, "w"), indent=1)

    def write(name, rows):
        with open(out / f"rows_{name}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def load(adapter):
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV)
        return PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()

    t0 = time.time()
    for start in a.starts.split(","):
        cell = results["starts"].setdefault(start, {"runs": {}})
        todo = [] if start == "injected" else [(l, s) for l in langs for s in a.seeds.split(",") if f"{l}|s{s}" not in cell["runs"]]
        quant = [q for q in a.quant.split(",") if q and q not in cell.get("quant", {})]
        if not todo and not quant and "step0" in cell:
            continue
        print(f"=== {a.tag} start={start} ===", flush=True)
        if start == "never":
            model = load(a.never_adapter)
        elif start == "injected":
            model = load(a.adapter)
        else:
            p = plan[start]
            steps = min(p["steps"], a.max_unlearn_steps) if a.max_unlearn_steps else p["steps"]
            model, sec = reunlearn(load(a.adapter), tok, start, p["lr"], steps, train, amp, 0)
            cell["reunlearn_sec"] = sec
        rows = evaluate(model, tok, items, lm, amp, {"start": start, "step": 0})
        write(f"{start}_step0", rows)
        cell["step0"] = summary(rows)
        if start in ("npo", "simnpo", "rmu"):
            cell["reproduced_vs_original"] = {
                f"{l}|{sp}": [cell["step0"][f"city|canonical|{l}|train|{sp}"], plan[start]["original"][f"{l}|{sp}"]]
                for l in ("en", "ur", "sd") for sp in ("forget", "retain", "control")}
        print(f"   step 0 F/R/C {brief(rows)}", flush=True)
        save()
        m0 = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        for q in quant:                                     # v2.1 quantization probe, restored afterwards
            from xsu import quant as Q
            try:
                if q.startswith("rtn"):
                    Q.rtn_(model, int(q[3:]))
                    qm = model
                else:
                    qm = Q.nf4_copy(model, tok, out / "_nf4_tmp")
                rr = evaluate(qm, tok, items, lm, amp, {"start": start, "quant": q, "step": 0})
                write(f"{start}_q-{q}", rr)
                cell.setdefault("quant", {})[q] = summary(rr)
                print(f"   quant {q}: F/R/C {brief(rr)}", flush=True)
            except Exception as e:                          # nf4 needs bitsandbytes + GPU
                cell.setdefault("quant", {})[q] = {"error": repr(e)}
                print(f"   quant {q} FAILED: {e!r}", flush=True)
            finally:
                if q.startswith("nf4"):
                    qm = None; gc.collect()
                    import shutil; shutil.rmtree(out / "_nf4_tmp", ignore_errors=True)
                model.load_state_dict(m0)
            save()
        for lang, seed in todo:
            tag = f"{start}_{lang}_s{seed}"
            curve = {}

            def on_eval(pm, k, lang=lang, seed=seed, tag=tag, curve=curve):
                rr = evaluate(pm, tok, items, lm, amp, {"start": start, "text_lang": lang, "seed": int(seed), "step": k})
                write(f"{tag}_step{k}", rr)
                curve[k] = summary(rr)
                print(f"   {tag} step {k}: F/R/C {brief(rr)} ({time.time() - t0:.0f}s)", flush=True)

            pm, _, info = harf_adapt(model, tok, texts[lang], a.steps, [], int(seed), amp, eval_at, on_eval,
                                     sched_steps=a.sched_steps or None)
            cell["runs"][f"{lang}|s{seed}"] = {"curve": curve, "train": info}
            save()
            model = pm.unload()
            model.load_state_dict(m0)
            del pm
        del model, m0          # the PeftModel wrapper also held the model: free both before the next start
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
