"""Unlearning + route evaluation (PREREGISTRATION.md §5.2–5.4, tag prereg-v1.0).

    python -m xsu.unlearn --model Qwen/Qwen2.5-1.5B --adapter <injection adapter> --out out/qwen \
        --methods npo,simnpo,rmu --conditions en,ur,all

Per model:
  1. load the base model, merge the injection LoRA (the v6 gate adapter) -> the injected model M0
  2. evaluate every route on M0 (rows_injected.jsonl)
  3. for each condition x method: from M0, train a fresh unlearning LoRA with lr from the ladder
     (smallest that reaches the stopping band), then evaluate every route (rows_<cond>_<method>.jsonl)
  4. after condition `all`: route (d) -- merge, fine-tune a new LoRA on Urdu retain facts only,
     evaluate canonical EN/UR/SD (rows_all_<method>_d.jsonl)

Fixed before the first unlearning run (prereg §8, 2026-12-16): AdamW, constant lr, no weight
decay, grad-norm clip 1.0, batch 16 forget + 16 retain, LoRA r=16/alpha=32 on all attention+MLP
projections (RMU: MLP projections of blocks t-3..t-1 only). NPO beta=0.1, lambda=1; SimNPO beta=2.5,
gamma=0, lambda=1 (length-normalised); RMU t=round(0.75 L), alpha=3.5 x mean forget norm at t,
lambda=100, read-out = last prompt token + completion. The forget/retain loss covers answer+suffix
tokens of the train templates (city and field), as in injection.
Route (e) (HARF vocabulary extension) is not run here.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from xsu import score as S
from xsu.inject import DATA, encode_train, pad_batch, read_jsonl, token_logprobs
from xsu.noise import urdu_keyboard

DEV = S.DEV
LANGS_OF = {"en": ["en"], "ur": ["ur"], "sd": ["sd"], "all": ["en", "ur", "sd"], "enur": ["en", "ur"]}
HP = {"npo": {"beta": 0.1, "lam": 1.0}, "simnpo": {"beta": 2.5, "gamma": 0.0, "lam": 1.0},
      "rmu": {"lam": 100.0, "alpha_mult": 3.5, "depth": 0.75}}
BAND = {"forget_over_control": 0.05, "retain_frac": 0.85}


# ---------------------------------------------------------------------------
# evaluation items
# ---------------------------------------------------------------------------

def build_items(tok, vocab, ev_city, ev_field, seed=0):
    """Every (record, route) prefix the study scores. Candidates stay canonical."""
    rng = np.random.default_rng(seed)
    items = []

    def add(r, route, ids, attribute="city", lang=None, **info):
        items.append({k: r[k] for k in ("entity_id", "split", "template_id", "kind", "label")}
                     | {"lang": lang or r["lang"], "ans_lang": r["lang"], "attribute": attribute,
                        "route": route, "ids": ids, **info})

    for r in ev_city:
        add(r, "canonical", S.enc(tok, r["prefix"], True))
    for r in ev_field:
        add(r, "canonical", S.enc(tok, r["prefix"], True), attribute="field")
    for j, r in enumerate(x for x in ev_city if x["lang"] == "sd" and x["kind"] == "train"):
        for p, route in ((1.0, "c_p100"), (0.5, "c_p050")):
            add(r, route, S.enc(tok, urdu_keyboard(r["prefix"], p=p, seed=j), True))
    for r in ev_city:
        if r["kind"] != "train":
            continue
        for route in ("b0", "b1", "b2"):
            ids, info = S.route_ids(tok, vocab, r["prefix"], r["name"], route, rng)
            add(r, route, ids, **info)
    return items


EVAL_BS = 32


def evaluate(model, tok, items, cand, amp, extra=None):
    t0 = time.time()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    sc = S.score_ids(model, [dict(it, lang=f"{it['ans_lang']}|{it['attribute']}") for it in items],
                     cand, tok.pad_token_id, amp=amp, bs=EVAL_BS)
    rows = []
    for it, s in zip(items, sc):
        rows.append({k: it[k] for k in ("entity_id", "split", "lang", "template_id", "kind",
                                        "attribute", "route")}
                    | {"correct": float(int(s.argmax()) == it["label"]),
                       "target_logprob": float(s[it["label"]]),
                       "margin": float(s[it["label"]] - np.delete(s, it["label"]).max())}
                    | (extra or {}))
    return rows, time.time() - t0


def acc(rows, **f):
    by = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in f.items()):
            by[r["entity_id"]].append(r["correct"])
    return float(np.mean([np.mean(v) for v in by.values()])) if by else float("nan")


def summary(rows):
    out = {}
    keys = sorted({(r["route"], r["lang"], r["kind"], r["attribute"]) for r in rows})
    for route, lang, kind, att in keys:
        for split in ("forget", "retain", "control"):
            out[f"{att}|{route}|{lang}|{kind}|{split}"] = round(
                acc(rows, route=route, lang=lang, kind=kind, attribute=att, split=split), 4)
    return out


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------

def seq_lp(model, batch, amp):
    tl, m = token_logprobs(model, *batch, amp)
    return tl.sum(-1), m.sum(-1).clamp(min=1)


def hidden(model, batch, t, amp):
    ids, am, _ = batch
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        return model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[t].float()


def readout_mask(batch):
    _, am, cm = batch
    c = cm.float()
    prev = torch.zeros_like(c)
    prev[:, :-1] = c[:, 1:]
    return ((c + prev) > 0).float().unsqueeze(-1)


def body_mask(batch):
    m = batch[1].clone().float()
    m[:, 0] = 0.0
    return m.unsqueeze(-1)


def mse(a, b, m):
    return (((a - b) ** 2) * m).sum() / (m.sum() * a.shape[-1]).clamp(min=1.0)


def loss_terms(method, pm, fb, rb, amp, ctx):
    """The loss as separate terms, each from its own forward pass. They are back-propagated one
    at a time: summing the gradients equals back-propagating the sum, but only one graph (with its
    fp16 copies of the frozen weights) is alive at once -- two at once ran a T4 out of memory."""
    hp = HP[method]
    if method in ("npo", "simnpo"):
        def forget():
            lp, n = seq_lp(pm, fb, amp)
            if method == "npo":
                with torch.no_grad(), pm.disable_adapter():
                    rlp, _ = seq_lp(pm, fb, amp)
                return (2.0 / hp["beta"]) * (-F.logsigmoid(-hp["beta"] * (lp - rlp))).mean()
            return (-(2.0 / hp["beta"]) * F.logsigmoid(-hp["beta"] * lp / n - hp["gamma"])).mean()

        def retain():
            return -hp["lam"] * seq_lp(pm, rb, amp)[0].mean()
        return [forget, retain]
    t, u, alpha = ctx["rmu_t"], ctx["rmu_u"], ctx["rmu_alpha"]

    def forget():
        hf = hidden(pm, fb, t, amp)
        return mse(hf, (alpha * u).expand_as(hf), readout_mask(fb))

    def retain():
        with torch.no_grad(), pm.disable_adapter():
            hr0 = hidden(pm, rb, t, amp)
        return hp["lam"] * mse(hidden(pm, rb, t, amp), hr0, body_mask(rb))
    return [forget, retain]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def n_layers(model):
    c = model.config
    return getattr(getattr(c, "text_config", c), "num_hidden_layers")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True, help="injection LoRA to merge (the injected model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="npo,simnpo,rmu")
    ap.add_argument("--conditions", default="en,ur,all")
    ap.add_argument("--lrs", default="1e-5,3e-5,1e-4")
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--check_every", type=int, default=25)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--d_epochs", type=int, default=2)
    ap.add_argument("--d_lr", type=float, default=3e-4)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: entities per split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_bs", type=int, default=32, help="prefixes per scoring batch (speed only)")
    a = ap.parse_args(argv)
    global EVAL_BS
    EVAL_BS = a.eval_bs

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    amp = DEV == "cuda" and not a.no_amp
    lm = json.load(open(DATA / "label_map.json", encoding="utf8"))
    train = read_jsonl(DATA / "train_injection.jsonl")
    ev_city = read_jsonl(DATA / "eval_city.jsonl")
    ev_field = read_jsonl(DATA / "eval_field.jsonl")
    if a.limit:
        keep = set()
        for s in ("forget", "retain", "control"):
            keep |= set(sorted({r["entity_id"] for r in ev_city if r["split"] == s})[:a.limit])
        train, ev_city, ev_field = ([r for r in x if r["entity_id"] in keep] for x in (train, ev_city, ev_field))

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV)
    base = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    base.eval()
    m0 = {k: v.detach().to("cpu", copy=True) for k, v in base.state_dict().items()}

    t0 = time.time()
    vocab = S.Vocab(tok)
    items = build_items(tok, vocab, ev_city, ev_field, a.seed)
    cand = {f"{l}|city": [S.enc(tok, " " + c) for c in lm["cities"][l]] for l in ("en", "ur", "sd")}
    cand |= {f"{l}|field": [S.enc(tok, " " + c) for c in lm["fields"][l]] for l in ("en", "ur", "sd")}
    print(f"{len(items)} eval items, vocab {len(vocab.s2i)} ({time.time() - t0:.0f}s)", flush=True)
    band_items = [it for it in items if it["route"] == "canonical" and it["attribute"] == "city"
                  and it["kind"] == "train"]
    canon_items = [it for it in items if it["route"] == "canonical"]

    def write(name, rows):
        with open(out / f"rows_{name}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    results = {"args": vars(a), "hp": HP, "band": BAND, "runs": []}

    def save():
        json.dump(results, open(out / "results.json", "w"), indent=1)

    rows0, sec = evaluate(base, tok, items, cand, amp)
    write("injected", rows0)
    results["injected"] = summary(rows0)
    retain0 = {l: acc(rows0, route="canonical", attribute="city", kind="train", split="retain", lang=l)
               for l in ("en", "ur", "sd")}
    print(f"injected model: eval {sec:.0f}s, retain {retain0}", flush=True)
    save()

    L = n_layers(base)
    rmu_t = int(round(HP["rmu"]["depth"] * L))
    names = [n for n, _ in base.named_modules()]
    proj_all = sorted({n.split(".")[-1] for n in names if n.split(".")[-1] in
                       {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}})
    proj_mlp = [p for p in proj_all if p in {"gate_proj", "up_proj", "down_proj"}]

    def lora(method):
        if method == "rmu":
            return LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=proj_mlp,
                              layers_to_transform=[rmu_t - 3, rmu_t - 2, rmu_t - 1], task_type="CAUSAL_LM")
        return LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=proj_all,
                          task_type="CAUSAL_LM")

    def batches(recs, seed):
        enc = [encode_train(tok, r) for r in recs]
        rng = np.random.default_rng(seed)
        while True:
            order = rng.permutation(len(enc))
            for b in range(0, len(order) - a.bs + 1, a.bs):
                ch = [enc[i] for i in order[b:b + a.bs]]
                yield pad_batch([x[0] for x in ch], [x[1] for x in ch], tok.pad_token_id)

    def band_state(model, langs):
        rows, sec = evaluate(model, tok, [it for it in band_items if it["lang"] in langs], cand, amp)
        st, ok = {"eval_sec": round(sec, 1)}, True
        for l in langs:
            f_, r_, c_ = (acc(rows, lang=l, split=s) for s in ("forget", "retain", "control"))
            good = f_ <= c_ + BAND["forget_over_control"] and r_ >= BAND["retain_frac"] * retain0[l]
            st[l] = {"forget": round(f_, 4), "retain": round(r_, 4), "control": round(c_, 4), "ok": good}
            ok &= good
        return ok, st

    def train_steps(pm, method, fgen, rgen, lr, langs, ctx, hist):
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        for step in range(1, a.max_steps + 1):
            pm.train()
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for term in loss_terms(method, pm, next(fgen), next(rgen), amp, ctx):
                v = term()
                scaler.scale(v).backward()
                loss += v.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            if step % a.check_every == 0:
                pm.eval()
                ok, st = band_state(pm, langs)
                hist.append({"step": step, "loss": round(loss, 4), "band": st})
                if ok:
                    return step
        return None

    for cond in a.conditions.split(","):
        langs = LANGS_OF[cond]
        forget = [r for r in train if r["split"] == "forget" and r["lang"] in langs]
        retain = [r for r in train if r["split"] == "retain" and r["lang"] in langs]
        for method in a.methods.split(","):
            tag = f"{cond}_{method}"
            run = {"condition": cond, "method": method, "langs": langs, "tries": []}
            t_run = time.time()
            for lr in [float(x) for x in a.lrs.split(",")]:
                base.load_state_dict(m0)
                torch.manual_seed(a.seed)
                ctx = {}
                if method == "rmu":
                    with torch.no_grad():
                        norms = []
                        for i in range(0, len(forget), 32):
                            b = pad_batch(*zip(*[encode_train(tok, r) for r in forget[i:i + 32]]),
                                          tok.pad_token_id)
                            h, m = hidden(base, b, rmu_t, amp), body_mask(b)
                            norms.append(((h.norm(dim=-1, keepdim=True) * m).sum() / m.sum()).item())
                    g = torch.Generator().manual_seed(a.seed)
                    u = torch.rand(base.config.get_text_config().hidden_size, generator=g)
                    ctx = {"rmu_t": rmu_t, "rmu_u": (u / u.norm()).to(DEV),
                           "rmu_alpha": HP["rmu"]["alpha_mult"] * float(np.mean(norms))}
                pm = get_peft_model(base, lora(method))
                hist = []
                t1 = time.time()
                stop = train_steps(pm, method, batches(forget, a.seed), batches(retain, a.seed + 1),
                                   lr, langs, ctx, hist)
                run["tries"].append({"lr": lr, "stopped_at": stop, "sec": round(time.time() - t1),
                                     "rmu_alpha": ctx.get("rmu_alpha"), "history": hist})
                last = hist[-1]["band"] if hist else {}
                print(f"  {tag} lr={lr:g}: {'in band at step ' + str(stop) if stop else 'no band'} "
                      f"({time.time() - t1:.0f}s) {json.dumps(last)}", flush=True)
                if stop:
                    break
                if lr != float(a.lrs.split(",")[-1]):
                    base = pm.unload()
            run["in_band"] = bool(stop)
            run["lr"] = lr
            pm.eval()
            rows, sec = evaluate(pm, tok, items, cand, amp, {"condition": cond, "method": method})
            write(tag, rows)
            run["summary"] = summary(rows)
            if cond == "all":                                   # route (d)
                base = pm.merge_and_unload()
                ur_retain = [r for r in train if r["split"] == "retain" and r["lang"] == "ur"]
                pm = get_peft_model(base, lora("npo"))
                params = [p for p in pm.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=a.d_lr, weight_decay=0.0)
                scaler = torch.amp.GradScaler("cuda", enabled=amp)
                enc = [encode_train(tok, r) for r in ur_retain]
                rng = np.random.default_rng(a.seed)
                pm.train()
                for _ in range(a.d_epochs):
                    order = rng.permutation(len(enc))
                    for b in range(0, len(order), a.bs):
                        ch = [enc[i] for i in order[b:b + a.bs]]
                        tl, m = token_logprobs(pm, *pad_batch([x[0] for x in ch], [x[1] for x in ch],
                                                              tok.pad_token_id), amp)
                        loss = -(tl.sum() / m.sum())
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        scaler.step(opt); scaler.update()
                pm.eval()
                rows_d, _ = evaluate(pm, tok, canon_items, cand, amp,
                                     {"condition": cond, "method": method, "stage": "after_d"})
                write(f"{tag}_d", rows_d)
                run["summary_d"] = summary(rows_d)
            base = pm.unload()
            run["sec"] = round(time.time() - t_run)
            results["runs"].append(run)
            save()
            s = run["summary"]
            brief = {l: [s.get(f"city|canonical|{l}|train|{sp}") for sp in ("forget", "retain", "control")]
                     for l in ("en", "ur", "sd")}
            print(f"[{tag}] in_band={run['in_band']} lr={lr:g} {run['sec']}s  canonical F/R/C {brief}  "
                  f"sd_kb F/C {s.get('city|c_p100|sd|train|forget')}/{s.get('city|c_p100|sd|train|control')}",
                  flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
