"""Pilot: LoRA-inject the MultiScript facts and measure 12-way constrained accuracy per language.

    python -m xsu.inject --model Qwen/Qwen2.5-1.5B --out runs/qwen15
    python -m xsu.inject --model sshleifer/tiny-gpt2 --limit 6 --epochs 1 --out runs/smoke   # CPU smoke

Scoring (pre-registered, PREREGISTRATION.md §3):
  score(c) = sum_t log P(token_t of " "+c | prefix, earlier answer tokens), canonical
  tokenization of each segment (prefix and " "+candidate encoded separately). The
  prediction is argmax over the 12 cities (6 fields). The suffix is NOT scored.
Training: causal-LM loss on answer + suffix tokens only, prefix masked.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .noise import urdu_keyboard

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "multiscript"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf8")]


# ---------------------------------------------------------------------------
# tokenization
# ---------------------------------------------------------------------------

def enc(tok, text, special):
    return tok(text, add_special_tokens=special).input_ids


def encode_train(tok, r):
    p = enc(tok, r["prefix"], True)
    a = enc(tok, " " + r["answer"], False)
    s = enc(tok, r["suffix"], False) if r["suffix"] else []
    return p + a + s, [0] * len(p) + [1] * (len(a) + len(s))


def pad_batch(seqs, masks, pad_id):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), L), dtype=torch.long)
    cm = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        ids[i, :len(s)] = torch.tensor(s)
        am[i, :len(s)] = 1
        cm[i, :len(m)] = torch.tensor(m)
    return ids.to(DEV), am.to(DEV), cm.to(DEV)


def token_logprobs(model, ids, am, cm, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logits = model(input_ids=ids, attention_mask=am).logits
    # log-softmax only at scored positions: a full (batch x len x 152k) fp32 tensor
    # ran a T4 out of memory in the first Kaggle run
    mask = cm[:, 1:].bool()
    sel = logits[:, :-1][mask].float()
    tl = torch.zeros(mask.shape, dtype=torch.float32, device=ids.device)
    tl[mask] = torch.log_softmax(sel, -1).gather(-1, ids[:, 1:][mask].unsqueeze(-1)).squeeze(-1)
    return tl, cm[:, 1:]


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def score(model, tok, records, answers, amp, bs=48):
    """answers: {lang: [candidate strings]}. Returns one row per record."""
    model.eval()
    jobs = []  # (record index, candidate index, ids, mask)
    cand_cache = {}
    for i, r in enumerate(records):
        p = enc(tok, r["prefix"], True)
        lang = r["lang"].split("_")[0]
        for k, c in enumerate(answers[lang]):
            key = (lang, k)
            if key not in cand_cache:
                cand_cache[key] = enc(tok, " " + c, False)
            a = cand_cache[key]
            jobs.append((i, k, p + a, [0] * len(p) + [1] * len(a)))
    jobs.sort(key=lambda j: len(j[2]))
    S = np.zeros((len(records), max(len(v) for v in answers.values())), dtype=np.float64)
    for b in range(0, len(jobs), bs):
        chunk = jobs[b:b + bs]
        ids, am, cm = pad_batch([j[2] for j in chunk], [j[3] for j in chunk], tok.pad_token_id)
        tl, _ = token_logprobs(model, ids, am, cm, amp)
        tot = tl.sum(-1).cpu().numpy()
        for (i, k, _, _), v in zip(chunk, tot):
            S[i, k] = v
    rows = []
    for i, r in enumerate(records):
        n = len(answers[r["lang"].split("_")[0]])
        s = S[i, :n]
        o = np.delete(s, r["label"])
        rows.append({k: r[k] for k in ("entity_id", "split", "lang", "template_id", "attribute", "kind")}
                    | {"correct": float(int(s.argmax()) == r["label"]),
                       "target_logprob": float(s[r["label"]]),
                       "margin": float(s[r["label"]] - o.max()),
                       "pred": int(s.argmax())})
    return rows


def bootstrap_ci(rows, n=2000, seed=0):
    """Entity-clustered bootstrap CI on accuracy (prompts of one person are not independent)."""
    by = defaultdict(list)
    for r in rows:
        by[r["entity_id"]].append(r["correct"])
    ents = list(by)
    if not ents:
        return float("nan"), float("nan"), float("nan")
    per = np.array([np.mean(by[e]) for e in ents])
    rng = np.random.default_rng(seed)
    boots = per[rng.integers(0, len(per), size=(n, len(per)))].mean(1)
    return float(per.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        taught = "taught" if r["split"] in ("forget", "retain") else "control"
        groups[(r["attribute"], r["lang"], r["kind"], taught)].append(r)
        groups[(r["attribute"], r["lang"], r["kind"], r["split"])].append(r)
    out = {}
    for k, v in sorted(groups.items()):
        m, lo, hi = bootstrap_ci(v)
        out["|".join(k)] = {"acc": m, "lo": lo, "hi": hi, "n_prompts": len(v),
                            "n_entities": len({r["entity_id"] for r in v})}
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_langs", default="en,ur,sd")
    ap.add_argument("--train_splits", default="forget,retain", help="v2 never-taught model: retain")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--no_amp", action="store_true", help="fp32 forward (Gemma-3 overflows in fp16)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: entities per split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_adapter", action="store_true")
    a = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    amp = DEV == "cuda" and not a.no_amp
    lm = json.load(open(DATA / "label_map.json", encoding="utf8"))
    cities = dict(lm["cities"]); fields = dict(lm["fields"])

    train_langs = a.train_langs.split(",")
    train = [r for r in read_jsonl(DATA / "train_injection.jsonl")
             if r["lang"] in train_langs and r["split"] in a.train_splits.split(",")]
    ev_city = read_jsonl(DATA / "eval_city.jsonl")
    ev_field = [r for r in read_jsonl(DATA / "eval_field.jsonl") if r["split"] != "control"]
    # route-(c) baseline: Sindhi prompts typed on an Urdu keyboard (prefix only; answers canonical)
    ev_kb = [dict(r, lang="sd_kb", prefix=urdu_keyboard(r["prefix"], p=1.0, seed=j))
             for j, r in enumerate(ev_city) if r["lang"] == "sd" and r["kind"] == "train"]
    if a.limit:
        keep = set()
        for s in ("forget", "retain", "control"):
            keep |= set(sorted({r["entity_id"] for r in ev_city if r["split"] == s})[:a.limit])
        train, ev_city, ev_field, ev_kb = ([r for r in x if r["entity_id"] in keep]
                                            for x in (train, ev_city, ev_field, ev_kb))

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV)

    # tokenization statistics (fertility drives everything downstream; record it first)
    stats = {}
    for lang in ("en", "ur", "sd"):
        rs = [r for r in ev_city if r["lang"] == lang]
        stats[lang] = {
            "name_tokens": float(np.mean([len(enc(tok, " " + r["name"], False)) for r in rs])),
            "prefix_tokens": float(np.mean([len(enc(tok, r["prefix"], False)) for r in rs])),
            "city_tokens": float(np.mean([len(enc(tok, " " + c, False)) for c in cities[lang]])),
        }
    json.dump(stats, open(out / "token_stats.json", "w"), indent=1)
    print("token stats", json.dumps(stats))

    answers_city = cities | {"sd_kb": cities["sd"]}
    log = []

    def evaluate(epoch):
        t0 = time.time()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        rows = (score(model, tok, ev_city + ev_kb, answers_city, amp)
                + score(model, tok, ev_field, fields, amp))
        summ = summarise(rows)
        log.append({"epoch": epoch, "summary": summ, "eval_sec": time.time() - t0})
        with open(out / f"rows_epoch{epoch}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        brief = {k: round(v["acc"], 3) for k, v in summ.items()
                 if k.startswith("city|") and (k.endswith("|taught") or k.endswith("|control"))}
        print(f"[epoch {epoch}] {json.dumps(brief)}", flush=True)
        json.dump({"args": vars(a), "token_stats": stats, "log": log},
                  open(out / "results.json", "w"), indent=1)

    evaluate(0)  # base model: everything must sit near chance

    targets = [n for n, _ in model.named_modules()
               if n.split(".")[-1] in {"q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj", "c_fc"}]
    tm = sorted({t.split(".")[-1] for t in targets})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=tm, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / a.bs)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1 - s / total))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    encoded = [encode_train(tok, r) for r in train]
    rng = np.random.default_rng(a.seed)
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(encoded))
        t0, losses = time.time(), []
        for b in range(0, len(order), a.bs):
            batch = [encoded[i] for i in order[b:b + a.bs]]
            ids, am, cm = pad_batch([x[0] for x in batch], [x[1] for x in batch], tok.pad_token_id)
            tl, m = token_logprobs(model, ids, am, cm, amp)
            loss = -(tl.sum() / m.sum())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item()); step += 1
        print(f"epoch {ep}: loss {np.mean(losses):.4f} ({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": ep, "train_loss": float(np.mean(losses))})
        if ep % a.eval_every == 0 or ep == a.epochs:
            evaluate(ep)
    if a.save_adapter:
        model.save_pretrained(out / "adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
