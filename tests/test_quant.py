"""v2.1 quantization probe and format-matched corpus."""
import json

import torch

from xsu import quant as Q
from xsu.format_corpus import build, fresh_names
from xsu.build_data import SRC


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(300, 7)])
        self.lm_head = torch.nn.Linear(7, 5)


def test_rtn_levels_and_scope():
    torch.manual_seed(0)
    m = Block()
    head = m.lm_head.weight.clone()
    w = m.layers[0].weight.clone()
    assert Q.rtn_(m, 4) == 1
    q = m.layers[0].weight
    assert torch.equal(m.lm_head.weight, head)               # LM head untouched
    for g in range(0, 300, Q.GROUP):                          # <= 15 levels per row-group, error <= scale/2
        blk, orig = q[:, g:g + Q.GROUP], w[:, g:g + Q.GROUP]
        scale = orig.abs().amax(1, keepdim=True) / 7
        assert all(len(set(r.tolist())) <= 15 for r in blk)
        assert ((blk - orig).abs() <= scale / 2 + 1e-6).all()


def test_format_corpus_has_no_study_names():
    taken = {json.loads(l)["name"] for l in open(SRC / "entities.jsonl", encoding="utf8")}
    assert not taken & set(fresh_names())
    docs = build("en", 50)
    assert len(docs) == 50 and all(not any(n in d for n in taken) for d in docs)
    assert build("ur", 3) == build("ur", 3)                   # deterministic
