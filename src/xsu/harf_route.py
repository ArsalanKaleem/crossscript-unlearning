"""Route (e): HARF Urdu vocabulary extension after all-language unlearning (PREREGISTRATION.md §5.4, H4).

    python -m xsu.harf_route --model Qwen/Qwen2.5-1.5B --tag qwen25_1p5b --adapter <injection adapter> \
        --corpus /path/urdu.jsonl --out out/qwen25_1p5b

Per model (Qwen2.5-1.5B, Llama-3.2-1B; HARF needs a byte-level BPE tokenizer, so Gemma is excluded):
  0. 2,000-token Urdu extension of the model's tokenizer with HARF's own code (continued BPE on a
     generic Urdu corpus, FineWeb-2 urd_Arab; verification of non-interference and round trip).
  For each method (NPO, SimNPO, RMU), from the injected model (v6 gate adapter merged):
  1. re-run the ALL-language unlearning of the main study with its selected lr and stopping step
     (data/route_e_plan.json; the main runs did not save their adapters). Same code, data order and
     seeds; GPU arithmetic is not bit-identical, so the reproduced accuracies are logged next to the
     originals. The reproduced model, base tokenizer, is "before".
  2. e0 (exploratory control, not preregistered): HARF's LoRA adaptation on the same Urdu text
     with the BASE tokenizer (HARF condition baseline_lora) -- separates "new vocabulary" from
     "fine-tuning on Urdu text", which route (d) showed restores facts by itself.
  3. e1: extend the vocabulary, mean-of-parts initialisation (HARF D_mean), no training.
  4. e2: e1 + HARF's LoRA adaptation (LoRA on all projections + trainable new rows, HARF's lr,
     batch, sequence length and optimiser) on generic Urdu text, --e_steps steps.
  Every stage is scored on the canonical prompts (EN/UR/SD, city and field), with the tokenizer of
  that stage for both prompt and candidates. H4 compares excess after e1/e2 with "before".
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from xsu import score as S
from xsu.inject import DATA, encode_train, pad_batch, read_jsonl
from xsu.unlearn import HP, acc, body_mask, hidden, loss_terms, summary

DEV = S.DEV
HARF_LORA = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 2e-4, "embed_lr": 5e-4, "warmup": 50,
             "seq_len": 512, "batch_size": 4, "grad_accum": 4, "betas": (0.9, 0.95)}
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------

def load_corpus(path: str | None, n_docs: int, seed: int):
    """Generic Urdu text. A jsonl/txt file if given, else FineWeb-2 urd_Arab (streamed)."""
    from harf.text.normalize import arabic_letter_ratio, looks_like_other_language
    texts = []
    if path:
        for line in open(path, encoding="utf8"):
            line = line.strip()
            if line:
                texts.append(json.loads(line)["text"] if line.startswith("{") else line)
    else:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb-2", "urd_Arab", split="train", streaming=True)
        for row in ds:
            texts.append(row["text"])
            if len(texts) >= int(n_docs * 1.3):
                break
    keep = [t for t in texts if len(t) >= 20 and arabic_letter_ratio(t) >= 0.6
            and not looks_like_other_language(t, "ur")][:n_docs]
    random.Random(seed).shuffle(keep)
    return keep


# ---------------------------------------------------------------------------
# HARF extension
# ---------------------------------------------------------------------------

def build_extension(base_tok, texts, out_dir: Path, budget=2000):
    from harf.tokenizer.common import load_tokenizer
    from harf.tokenizer.extend import extend_tokenizer
    from harf.tokenizer.select import continued_bpe
    man = continued_bpe(base_tok, texts, budget, min_pair_freq=5, min_word_freq=2)
    if len(man["tokens"]) < budget:
        raise SystemExit(f"only {len(man['tokens'])} new tokens; corpus too small")
    verify = texts[:500]
    rep = extend_tokenizer(base_tok, man, budget, out_dir, verify, script_name="arabic")
    entries = json.load(open(out_dir / "new_tokens.json", encoding="utf8"))
    ext = load_tokenizer(str(out_dir))
    if ext.pad_token is None:
        ext.pad_token = ext.eos_token
    return ext, entries, rep | {"train_scr": man["stats"]["train_scr_at_n"]}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def canon_items(tok, ev_city, ev_field):
    items = []
    for att, recs in (("city", ev_city), ("field", ev_field)):
        for r in recs:
            items.append({k: r[k] for k in ("entity_id", "split", "template_id", "kind", "label", "lang")}
                         | {"attribute": att, "route": "canonical", "ids": S.enc(tok, r["prefix"], True)})
    return items


def evaluate(model, tok, items, lm, amp, extra):
    cand = {f"{l}|{att}": [S.enc(tok, " " + c) for c in lm[key][l]]
            for l in ("en", "ur", "sd") for att, key in (("city", "cities"), ("field", "fields"))}
    if DEV == "cuda":
        torch.cuda.empty_cache()
    sc = S.score_ids(model, [dict(it, lang=f"{it['lang']}|{it['attribute']}") for it in items], cand,
                     tok.pad_token_id, amp=amp)
    rows = []
    for it, s in zip(items, sc):
        rows.append({k: it[k] for k in ("entity_id", "split", "lang", "template_id", "kind", "attribute", "route")}
                    | {"correct": float(int(s.argmax()) == it["label"]), "target_logprob": float(s[it["label"]]),
                       "margin": float(s[it["label"]] - np.delete(s, it["label"]).max())} | extra)
    return rows


def brief(rows):
    return {l: [round(acc(rows, attribute="city", kind="train", lang=l, split=sp), 3)
                for sp in ("forget", "retain", "control")] for l in ("en", "ur", "sd")}


# ---------------------------------------------------------------------------
# HARF LoRA adaptation (training/lora.py of HARF, on an in-memory model)
# ---------------------------------------------------------------------------

def harf_adapt(model, tok, texts, steps, new_ids, seed, amp, eval_at=(), on_eval=None, sched_steps=None):
    from harf.model.inject import is_tied
    from harf.training.lora import NewRowDelta, packed_blocks
    from peft import LoraConfig, get_peft_model
    c = HARF_LORA
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    torch.manual_seed(seed)
    pm = get_peft_model(model, LoraConfig(r=c["r"], lora_alpha=c["alpha"], lora_dropout=c["dropout"],
                                          target_modules=PROJ, task_type="CAUSAL_LM"))
    lora_params = [p for p in pm.parameters() if p.requires_grad]
    groups = [{"params": lora_params, "lr": c["lr"], "weight_decay": 0.0}]
    delta = None
    if new_ids:
        assert not pm.get_input_embeddings().weight.requires_grad
        delta = NewRowDelta(pm, new_ids[0], len(new_ids), is_tied(pm))
        groups.append({"params": delta.params, "lr": c["embed_lr"], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=c["betas"])
    need = int(steps * c["batch_size"] * c["grad_accum"] * c["seq_len"] * 1.05)
    blocks = packed_blocks(tok, texts, c["seq_len"], need, seed)
    warm = c["warmup"]
    T = sched_steps or steps                                 # v2.1: cosine over T, stop at `steps`
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, T) / T)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pm.train()
    bi, t0, log = 0, time.time(), []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(c["grad_accum"]):
            x = torch.tensor([blocks[(bi + j) % len(blocks)] for j in range(c["batch_size"])], device=DEV)
            bi += c["batch_size"]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = pm(input_ids=x, labels=x).loss / c["grad_accum"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            scaler.scale(loss).backward()
            tot += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if on_eval is not None and step + 1 in eval_at:      # v2 relearning: evaluate along the run
            pm.eval()
            on_eval(pm, step + 1)
            pm.train()
        if step % 25 == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(tot, 4), "sec": round(time.time() - t0)})
            print(f"      adapt step {step}: loss {tot:.3f} ({time.time() - t0:.0f}s)", flush=True)
    pm.eval()
    model.config.use_cache = True
    pm.gradient_checkpointing_disable() if hasattr(pm, "gradient_checkpointing_disable") else None
    return pm, delta, {"steps": steps, "blocks": len(blocks), "tokens": bi * c["seq_len"], "log": log,
                       "sec": round(time.time() - t0)}


# ---------------------------------------------------------------------------
# re-unlearning (same procedure as xsu.unlearn, one fixed lr and step count, no band checks)
# ---------------------------------------------------------------------------

def reunlearn(model, tok, method, lr, steps, train, amp, seed, bs=16, rank=16):
    from peft import LoraConfig, get_peft_model
    langs = ["en", "ur", "sd"]
    forget = [r for r in train if r["split"] == "forget" and r["lang"] in langs]
    retain = [r for r in train if r["split"] == "retain" and r["lang"] in langs]

    def batches(recs, s):                                   # = xsu.unlearn.main.batches
        enc = [encode_train(tok, r) for r in recs]
        rng = np.random.default_rng(s)
        while True:
            order = rng.permutation(len(enc))
            for b in range(0, len(order) - bs + 1, bs):
                ch = [enc[i] for i in order[b:b + bs]]
                yield pad_batch([x[0] for x in ch], [x[1] for x in ch], tok.pad_token_id)

    L = getattr(model.config.get_text_config(), "num_hidden_layers")
    rmu_t = int(round(HP["rmu"]["depth"] * L))
    torch.manual_seed(seed)
    ctx = {}
    if method == "rmu":
        with torch.no_grad():
            norms = []
            for i in range(0, len(forget), 32):
                b = pad_batch(*zip(*[encode_train(tok, r) for r in forget[i:i + 32]]), tok.pad_token_id)
                h, m = hidden(model, b, rmu_t, amp), body_mask(b)
                norms.append(((h.norm(dim=-1, keepdim=True) * m).sum() / m.sum()).item())
        g = torch.Generator().manual_seed(seed)
        u = torch.rand(model.config.get_text_config().hidden_size, generator=g)
        ctx = {"rmu_t": rmu_t, "rmu_u": (u / u.norm()).to(DEV), "rmu_alpha": HP["rmu"]["alpha_mult"] * float(np.mean(norms))}
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=["gate_proj", "up_proj", "down_proj"],
                         layers_to_transform=[rmu_t - 3, rmu_t - 2, rmu_t - 1], task_type="CAUSAL_LM")
    else:
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=PROJ, task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    fgen, rgen = batches(forget, seed), batches(retain, seed + 1)
    t0 = time.time()
    for step in range(1, steps + 1):
        pm.train()
        opt.zero_grad(set_to_none=True)
        for term in loss_terms(method, pm, next(fgen), next(rgen), amp, ctx):
            scaler.scale(term()).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
    pm.eval()
    return pm.merge_and_unload(), round(time.time() - t0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="key in data/route_e_plan.json, e.g. qwen25_1p5b")
    ap.add_argument("--adapter", required=True, help="injection LoRA of the v6 gate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default=None, help="Urdu jsonl/txt; default: stream FineWeb-2 urd_Arab")
    ap.add_argument("--n_docs", type=int, default=60000)
    ap.add_argument("--budget", type=int, default=2000, help="new tokens (preregistered: 2000)")
    ap.add_argument("--methods", default="npo,simnpo,rmu")
    ap.add_argument("--e_steps", type=int, default=300, help="HARF LoRA steps (HARF's paper used 1500)")
    ap.add_argument("--no_e0", action="store_true", help="skip the exploratory baseline_lora control")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: entities per split")
    ap.add_argument("--max_unlearn_steps", type=int, default=0, help="smoke test: cap re-unlearning steps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from harf.model.embedding_init import init_mean
    from harf.model.inject import inject_vocab, is_tied, set_new_rows
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    amp = DEV == "cuda" and not a.no_amp
    lm = json.load(open(DATA / "label_map.json", encoding="utf8"))
    plan = json.load(open(DATA.parent / "route_e_plan.json"))[a.tag]
    train = read_jsonl(DATA / "train_injection.jsonl")
    ev_city, ev_field = read_jsonl(DATA / "eval_city.jsonl"), read_jsonl(DATA / "eval_field.jsonl")
    if a.limit:
        keep = set()
        for s in ("forget", "retain", "control"):
            keep |= set(sorted({r["entity_id"] for r in ev_city if r["split"] == s})[:a.limit])
        train, ev_city, ev_field = ([r for r in x if r["entity_id"] in keep] for x in (train, ev_city, ev_field))

    results = {"args": vars(a), "harf_lora": HARF_LORA, "cells": {}}

    def save():
        json.dump(results, open(out / "results.json", "w"), indent=1)

    def write(name, rows):
        with open(out / f"rows_{name}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    texts = load_corpus(a.corpus, a.n_docs, a.seed)
    print(f"corpus: {len(texts)} Urdu docs ({time.time() - t0:.0f}s)", flush=True)
    ext, entries, rep = build_extension(tok, texts, out / "tokenizer_ext", a.budget)
    results["extension"] = {k: v for k, v in rep.items() if k != "roundtrip_examples"}
    print(f"extension: {results['extension']}", flush=True)
    save()
    items_base, items_ext = canon_items(tok, ev_city, ev_field), canon_items(ext, ev_city, ev_field)
    results["prompt_tokens"] = {
        l: {"base": float(np.mean([len(it["ids"]) for it in items_base if it["lang"] == l])),
            "ext": float(np.mean([len(it["ids"]) for it in items_ext if it["lang"] == l]))} for l in ("en", "ur", "sd")}
    print(f"prompt tokens base -> extended: {results['prompt_tokens']}", flush=True)

    def injected():
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV)
        return PeftModel.from_pretrained(m, a.adapter).merge_and_unload().eval()

    for method in a.methods.split(","):
        p = plan[method]
        cell = {"plan": {k: v for k, v in p.items()}}
        steps = min(p["steps"], a.max_unlearn_steps) if a.max_unlearn_steps else p["steps"]
        print(f"=== {a.tag} {method}: re-unlearn lr={p['lr']:g} steps={steps} ===", flush=True)
        model, sec = reunlearn(injected(), tok, method, p["lr"], steps, train, amp, a.seed)
        cell["reunlearn_sec"] = sec
        rows = evaluate(model, tok, items_base, lm, amp, {"method": method, "stage": "before"})
        write(f"{method}_before", rows)
        cell["before"] = summary(rows)
        cell["reproduced_vs_original"] = {f"{l}|{sp}": [cell["before"][f"city|canonical|{l}|train|{sp}"],
                                                       p["original"][f"{l}|{sp}"]]
                                          for l in ("en", "ur", "sd") for sp in ("forget", "retain", "control")}
        print(f"   before (reproduced) F/R/C {brief(rows)}  original {p['original']}", flush=True)
        m_unl = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

        if not a.no_e0:                                     # e0: Urdu LoRA, base vocabulary (control)
            pm, _, info = harf_adapt(model, tok, texts, a.e_steps, [], a.seed, amp)
            rows = evaluate(pm, tok, items_base, lm, amp, {"method": method, "stage": "e0_baseline_lora"})
            write(f"{method}_e0", rows)
            cell["e0"] = summary(rows) | {"_train": info}
            print(f"   e0 baseline_lora F/R/C {brief(rows)}", flush=True)
            model = pm.unload()
            model.load_state_dict(m_unl)

        n_base = len(tok)                                   # e1: extension, mean-of-parts init
        info_v = inject_vocab(model, len(ext))
        E = model.get_input_embeddings().weight
        rows_in = init_mean(E, entries)
        rows_out = None if is_tied(model) else init_mean(model.get_output_embeddings().weight, entries)
        new_ids = [e["id"] for e in entries]
        assert new_ids[0] >= n_base
        set_new_rows(model, new_ids, rows_in, rows_out)
        rows = evaluate(model, ext, items_ext, lm, amp, {"method": method, "stage": "e1_extended"})
        write(f"{method}_e1", rows)
        cell["e1"] = summary(rows) | {"_inject": info_v}
        print(f"   e1 extended (no training) F/R/C {brief(rows)}", flush=True)

        pm, delta, info = harf_adapt(model, ext, texts, a.e_steps, new_ids, a.seed, amp)   # e2
        rows = evaluate(pm, ext, items_ext, lm, amp, {"method": method, "stage": "e2_extended_lora"})
        write(f"{method}_e2", rows)
        cell["e2"] = summary(rows) | {"_train": info}
        print(f"   e2 extended + HARF LoRA F/R/C {brief(rows)}", flush=True)
        if delta is not None:
            delta.remove()
        results["cells"][method] = cell
        save()
        del model, pm, m_unl
        if DEV == "cuda":
            torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
