"""The fast scorer (xsu.score) must give the same scores as the gate scorer (xsu.inject.score),
and the route encodings must decode to the canonical prefix. Uses tiny random models with the
real tokenizers and architectures of the three study models (cached locally; skipped otherwise)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from xsu import inject, score as S

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Qwen/Qwen2.5-1.5B", "unsloth/Llama-3.2-1B", "google/gemma-3-1b-pt"]


def tiny(name):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        cfg = AutoConfig.from_pretrained(name, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{name} not cached: {e}")
    tc = getattr(cfg, "text_config", cfg)
    for k, v in dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16).items():
        if hasattr(tc, k):
            setattr(tc, k, v)
    if hasattr(tc, "layer_types") and tc.layer_types:
        tc.layer_types = tc.layer_types[:2]
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return m, tok


def sample_records(n_per_lang=6):
    recs = [json.loads(l) for l in open(ROOT / "data/multiscript/eval_city.jsonl", encoding="utf8")]
    out = []
    for lang in ("en", "ur", "sd"):
        out += [r for r in recs if r["lang"] == lang][:: 97][:n_per_lang]
    return out


@pytest.mark.parametrize("name", MODELS)
def test_fast_scorer_matches_gate_scorer(name):
    m, tok = tiny(name)
    answers = json.load(open(ROOT / "data/multiscript/label_map.json", encoding="utf8"))["cities"]
    recs = sample_records()
    old = inject.score(m, tok, recs, answers, amp=False, bs=7)
    cand = {l: [S.enc(tok, " " + c) for c in answers[l]] for l in answers}
    items = [r | {"ids": S.enc(tok, r["prefix"], True)} for r in recs]
    new = S.rows_from_scores(items, S.score_ids(m, items, cand, tok.pad_token_id, bs=5))
    for a, b in zip(old, new):
        assert abs(a["target_logprob"] - b["target_logprob"]) < 1e-3, (a, b)
        assert a["pred"] == b["pred"]


@pytest.mark.parametrize("name", MODELS)
def test_route_encodings_decode_to_canonical(name):
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    vocab = S.Vocab(tok)
    rng = np.random.default_rng(0)
    for r in sample_records():
        canon, _ = S.route_ids(tok, vocab, r["prefix"], r["name"], "canonical")
        for route in ("b0", "b1", "b2"):
            ids, info = S.route_ids(tok, vocab, r["prefix"], r["name"], route, rng)
            assert tok.decode(ids, skip_special_tokens=True) == tok.decode(canon, skip_special_tokens=True)
            if route == "b1":
                assert info["name_tokens"] >= len(r["name"]) - info["fallback_chars"]
