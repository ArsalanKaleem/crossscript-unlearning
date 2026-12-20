"""Quantization probe (PREREGISTRATION_v2.1 §2).

rtn_(model, bits): weight-only symmetric round-to-nearest, per output row in groups of 128 input columns,
in place, on every nn.Linear inside the transformer blocks (embeddings and LM head untouched).
Callers restore the weights from a saved state dict afterwards.
nf4_copy(model, tok, tmp): bitsandbytes NF4 reload of a merged model (GPU only).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

GROUP = 128


def block_linears(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and ".layers." in f".{name}":
            yield name, mod


@torch.no_grad()
def rtn_(model, bits: int, group: int = GROUP) -> int:
    qmax = 2 ** (bits - 1) - 1
    n = 0
    for _, mod in block_linears(model):
        w = mod.weight.data
        rows, cols = w.shape
        pad = (-cols) % group
        x = torch.nn.functional.pad(w.float(), (0, pad)).view(rows, -1, group)
        scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
        q = (x / scale).round().clamp(-qmax, qmax) * scale
        mod.weight.data.copy_(q.view(rows, -1)[:, :cols].to(w.dtype))
        n += 1
    return n


def nf4_copy(model, tok, tmp: Path):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    tmp = Path(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    model.to(torch.float16).save_pretrained(tmp, safe_serialization=True)
    model.to(torch.float32)
    tok.save_pretrained(tmp)
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    q = AutoModelForCausalLM.from_pretrained(tmp, quantization_config=cfg, device_map={"": 0}).eval()
    return q
