"""Fast 12-way constrained scoring and route-specific prefix encodings.

The scorer is the measurement of PREREGISTRATION.md §3, unchanged:
  score(c) = sum_t log P(c_t | prefix, c_<t), argmax over the candidates.
Only the computation changes: each prefix is run ONCE, its KV cache is repeated for the K
candidates, and only the candidate tokens are fed again. tests/test_score.py checks that the
scores equal xsu.inject.score on small models of all three architectures.

Routes (§5.4) are different *prefix token ids*; candidates stay canonical:
  canonical  tok(prefix) as usual
  b0         name segment tokenized on its own (control for the segmentation boundary)
  b1         every character of the name a separate token
  b2         each name token of >= 2 chars split once at a uniformly random valid position
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# tokenization helpers
# ---------------------------------------------------------------------------

def enc(tok, text, special=False):
    return tok(text, add_special_tokens=special).input_ids


def special_prefix(tok, text):
    with_s, without = enc(tok, text, True), enc(tok, text, False)
    n = len(with_s) - len(without)
    assert with_s[n:] == without, "special tokens are not a pure prefix"
    return with_s[:n]


class Vocab:
    """Exact string -> single token id, for re-segmentation (b1, b2)."""

    def __init__(self, tok):
        self.tok = tok
        self.s2i: dict[str, int] = {}
        for i in range(len(tok)):
            s = tok.decode([i])
            if not s or "�" in s or i in tok.all_special_ids:
                continue
            if s not in self.s2i or enc(tok, s) == [i]:
                self.s2i[s] = i

    def char_ids(self, text):
        out, fallback = [], 0
        for ch in text:
            if ch in self.s2i:
                out.append(self.s2i[ch])
            else:                     # e.g. a char that only exists as byte tokens
                out += enc(self.tok, ch)
                fallback += 1
        return out, fallback

    def random_split(self, ids, rng):
        out, n_split = [], 0
        for i in ids:
            s = self.tok.decode([i])
            cuts = [k for k in range(1, len(s)) if s[:k] in self.s2i and s[k:] in self.s2i]
            if len(s) >= 2 and cuts:
                k = cuts[rng.integers(len(cuts))]
                out += [self.s2i[s[:k]], self.s2i[s[k:]]]
                n_split += 1
            else:
                out.append(i)
        return out, n_split


def split_name(prefix, name):
    i = prefix.index(name)
    pre, post = prefix[:i], prefix[i + len(name):]
    if pre.endswith(" "):             # keep the space with the name, as BPE does
        pre, name = pre[:-1], " " + name
    return pre, name, post


def route_ids(tok, vocab, prefix, name, route, rng=None):
    """Prefix token ids for a route. Returns (ids, info)."""
    if route == "canonical":
        return enc(tok, prefix, True), {}
    sp = special_prefix(tok, prefix)
    pre, nm, post = split_name(prefix, name)
    canon_name = enc(tok, nm)
    if route == "b0":
        name_ids, info = canon_name, {}
    elif route == "b1":
        name_ids, fb = vocab.char_ids(nm)
        info = {"fallback_chars": fb}
    elif route == "b2":
        name_ids, ns = vocab.random_split(canon_name, rng)
        info = {"n_split": ns}
    else:
        raise ValueError(route)
    assert tok.decode(name_ids) == tok.decode(canon_name), (route, nm)
    ids = sp + (enc(tok, pre) if pre else []) + name_ids + (enc(tok, post) if post else [])
    info["name_tokens"] = len(name_ids)
    return ids, info


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _repeat_cache(cache, k):
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(k)
        return cache
    return tuple(tuple(t.repeat_interleave(k, 0) for t in layer) for layer in cache)


@torch.no_grad()
def score_ids(model, items, cand_ids, pad_id, amp=False, bs=32):
    """items: dicts with 'ids' (prefix incl. specials), 'lang', 'label'.
    cand_ids: {lang: [[token ids of " "+candidate], ...]}. Returns an (n, K) score array per item
    (list of 1-D arrays, since K can differ by language) in the input order."""
    model.eval()
    out = [None] * len(items)
    by_lang = defaultdict(list)
    for i, it in enumerate(items):
        by_lang[it["lang"]].append(i)
    for lang, idx in by_lang.items():
        cands = cand_ids[lang]
        K, m = len(cands), max(len(c) for c in cands)
        first = torch.tensor([c[0] for c in cands], device=DEV)
        idx = sorted(idx, key=lambda i: len(items[i]["ids"]))
        for b in range(0, len(idx), bs):
            chunk = idx[b:b + bs]
            B, L = len(chunk), max(len(items[i]["ids"]) for i in chunk)
            ids = torch.full((B, L), pad_id, dtype=torch.long)
            am = torch.zeros((B, L), dtype=torch.long)
            for r, i in enumerate(chunk):                       # left padding
                s = items[i]["ids"]
                ids[r, L - len(s):] = torch.tensor(s)
                am[r, L - len(s):] = 1
            ids, am = ids.to(DEV), am.to(DEV)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=m > 1)
            lg = o.logits[:, -1].float()
            tot = (lg[:, first] - torch.logsumexp(lg, -1, keepdim=True))       # (B, K)
            if m > 1:
                cache = _repeat_cache(o.past_key_values, K)
                cont = torch.full((B * K, m - 1), pad_id, dtype=torch.long)
                cm = torch.zeros((B * K, m - 1), dtype=torch.long)
                tgt = torch.zeros((B * K, m - 1), dtype=torch.long)
                for r in range(B):
                    for k, c in enumerate(cands):
                        n = len(c) - 1
                        if n:
                            cont[r * K + k, :n] = torch.tensor(c[:-1])
                            tgt[r * K + k, :n] = torch.tensor(c[1:])
                            cm[r * K + k, :n] = 1
                cont, cm, tgt = cont.to(DEV), cm.to(DEV), tgt.to(DEV)
                am2 = torch.cat([am.repeat_interleave(K, 0), torch.ones_like(cm)], 1)
                pos2 = am.sum(-1).repeat_interleave(K, 0).unsqueeze(1) + torch.arange(m - 1, device=DEV)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    o2 = model(input_ids=cont, attention_mask=am2, position_ids=pos2,
                               past_key_values=cache, use_cache=False)
                lg2 = o2.logits
                del o2
                lp = torch.empty(tgt.shape, dtype=torch.float32, device=DEV)
                for c0 in range(0, lg2.shape[0], 64):      # fp32 log-softmax in chunks (T4 memory)
                    x = lg2[c0:c0 + 64].float()
                    lp[c0:c0 + 64] = x.gather(-1, tgt[c0:c0 + 64].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(x, -1)
                    del x
                del lg2, cache
                tot = tot + (lp * cm).sum(-1).view(B, K)
            tot = tot.cpu().numpy()
            for r, i in enumerate(chunk):
                out[i] = tot[r]
    return out


def rows_from_scores(items, scores, keys=("entity_id", "split", "lang", "template_id", "attribute", "kind")):
    rows = []
    for it, s in zip(items, scores):
        o = np.delete(s, it["label"])
        rows.append({k: it[k] for k in keys if k in it}
                    | {"route": it.get("route", "canonical"),
                       "correct": float(int(s.argmax()) == it["label"]),
                       "target_logprob": float(s[it["label"]]),
                       "margin": float(s[it["label"]] - o.max()), "pred": int(s.argmax())})
    return rows
