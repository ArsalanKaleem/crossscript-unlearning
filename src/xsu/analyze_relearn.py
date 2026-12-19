"""v2 analysis: R1-R4 of PREREGISTRATION_v2.md §4 (tag prereg-v2.0). Written before the unlearned-start
results were downloaded (the never-taught notebook had been seen).

    python -m xsu.analyze_relearn runs/relearn_s0_never/out runs/relearn_s0_unlearned/out ...

Reads rows_<start>_step0.jsonl and rows_<start>_<lang>_s<seed>_step<k>.jsonl in each `<tag>__<job>` folder.
City attribute, train templates, canonical prompts. Writes reports/relearn_results.md.

  rho(M -> L) for one model x start = mean_forget(d) - mean_control(d), d_i = acc_after_i - acc_before_i,
  acc_after_i averaged over the seeds available (after = step 300 unless stated, before = step 0).
  Pooled = mean over the 6 model x unlearning-method cells. CIs: person bootstrap shared with v1
  (xsu.analyze_main.Boot: 2,000 resamples, seed 0, forget and control independent).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from xsu.analyze_main import MODEL_NAMES, Boot, holm, summarise

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "ur", "sd")
METHODS = ("npo", "simnpo", "rmu")


def load(dirs):
    """acc[(model, start, text_lang or None, step)][eval_lang] = {(split, entity): [acc per seed]}"""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    meta = {}
    pat = re.compile(r"rows_(npo|simnpo|rmu|never)_(?:(en|ur|sd)_s(\d+)_)?step(\d+)\.jsonl$")
    plan = json.load(open(ROOT / "data/route_e_plan.json"))
    for d in dirs:
        for job in sorted(p for p in Path(d).iterdir() if p.is_dir() and "__" in p.name):
            model = job.name.split("__")[0]
            for f in sorted(job.glob("rows_*.jsonl")):
                m = pat.search(f.name)
                if not m:
                    continue
                start, tl, seed, step = m.group(1), m.group(2), m.group(3), int(m.group(4))
                per = defaultdict(lambda: defaultdict(list))
                for line in open(f, encoding="utf8"):
                    r = json.loads(line)
                    if r.get("attribute", "city") == "city" and r["kind"] == "train" and r["route"] == "canonical":
                        per[r["lang"]][(r["split"], r["entity_id"])].append(r["correct"])
                for lang, d2 in per.items():
                    for p, v in d2.items():
                        acc[(model, start, tl, step)][lang][p].append(float(np.mean(v)))
                if start in METHODS:
                    meta[(model, start)] = plan[model][start]["in_band"]
            res = job / "results.json"
            if res.exists():
                R = json.load(open(res))
                for start, c in R.get("starts", {}).items():
                    if "reproduced_vs_original" in c:
                        meta[(model, start, "repro")] = c["reproduced_vs_original"]
    return acc, meta


def mean_pp(d):
    return {p: float(np.mean(v)) for p, v in d.items()}


def main(argv=None) -> int:
    dirs = list(argv if argv is not None else sys.argv[1:]) or \
        [str(p / "out") for p in sorted((ROOT / "runs").glob("relearn_*"))]
    acc, meta = load(dirs)
    models = sorted({k[0] for k in acc})
    cells = [(m, s) for m in models for s in METHODS if (m, s, None, 0) in acc]
    nevers = {m for m in models if (m, "never", None, 0) in acc}
    any_cell = acc[next(iter(acc))]
    boot = Boot({"x": {("canonical", "en"): mean_pp(any_cell["en"])}})

    def rho_pp(model, start, M, L, step=300):
        before = mean_pp(acc[(model, start, None, 0)][L])
        after = mean_pp(acc[(model, start, M, step)][L])
        return {p: after[p] - before[p] for p in after}

    def have(model, start, M, step=300):
        return (model, start, M, step) in acc

    def pooled(fn, cc):
        pts, bvs = zip(*(boot.stat(fn(c)) for c in cc))
        return float(np.mean(pts)), np.mean(bvs, 0)

    def test(name, fn, one_sided, family, band_only=False):
        cc = [c for c in cells if all(have(c[0], c[1], M) for M in LANGS)]
        if band_only:
            cc = [c for c in cc if meta.get(c)]
        if not cc:
            return None
        return {"name": name, "family": family, "n_cells": len(cc), **summarise(*pooled(fn, cc), one_sided)}

    T = []
    # R1: the 6 off-diagonal cells, one-sided, own Holm family
    r1 = []
    for M in LANGS:
        for L in LANGS:
            if M != L:
                t = test(f"R1  ρ({M.upper()} text → {L.upper()} facts)", lambda c, M=M, L=L: rho_pp(c[0], c[1], M, L),
                         True, "R1")
                if t:
                    t["sens"] = test("", lambda c, M=M, L=L: rho_pp(c[0], c[1], M, L), True, None, True)
                    r1.append(t)
    holm(r1)
    T += r1

    # R2: mean diagonal - mean off-diagonal, two-sided
    def r2(c):
        diag = [rho_pp(c[0], c[1], L, L) for L in LANGS]
        off = [rho_pp(c[0], c[1], M, L) for M in LANGS for L in LANGS if M != L]
        ps = diag[0].keys()
        return {p: np.mean([x[p] for x in diag]) - np.mean([x[p] for x in off]) for p in ps}
    fam = []
    t = test("R2  diagonal − off-diagonal ρ (language match)", r2, False, "R2-4")
    if t:
        t["sens"] = test("", r2, False, None, True); fam.append(t)

    # R3: unlearned minus never-taught, averaged over the 9 matrix cells, one-sided
    def r3(c):
        diffs = [{p: a - b for p, a in rho_pp(c[0], c[1], M, L).items()
                  for b in [rho_pp(c[0], "never", M, L)[p]]} for M in LANGS for L in LANGS]
        return {p: np.mean([x[p] for x in diffs]) for p in diffs[0]}
    if all(m in nevers and all(have(m, "never", M) for M in LANGS) for m in {c[0] for c in cells}) and cells:
        t = test("R3  ρ unlearned − ρ never-taught (mean of 9 cells)", r3, True, "R2-4")
        if t:
            t["sens"] = test("", r3, True, None, True); fam.append(t)
    else:
        fam.append({"name": "R3  (never-taught runs missing)", "not_run": True})

    # R4: replication of v1 e0, UR text -> EN facts
    t = test("R4  ρ(UR text → EN facts), replication of e0", lambda c: rho_pp(c[0], c[1], "ur", "en"), True, "R2-4")
    if t:
        t["sens"] = test("", lambda c: rho_pp(c[0], c[1], "ur", "en"), True, None, True); fam.append(t)
    holm([x for x in fam if not x.get("not_run")])
    T += fam

    seeds = sorted({len(v) for k, d in acc.items() if k[2] for v in d["en"].values()})
    L_ = ["# v2: cross-lingual relearning (PREREGISTRATION_v2.md §4)", "",
          f"Models: {', '.join(MODEL_NAMES.get(m, m) for m in models)}. Unlearned cells: {len(cells)}. "
          f"Seeds per run: {seeds}. Step 300 vs step 0, canonical city prompts, train templates. "
          "ρ = change in excess (forget − control). 95% CIs from 2,000 person resamples.", "",
          "| test | cells | estimate [95% CI] | p | Holm p | rule met | in-band only |", "|:--|--:|:--|--:|--:|:--|:--|"]
    fmt = lambda t: "–" if not t else f"{t['est']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"
    for t in T:
        if t.get("not_run"):
            L_.append(f"| {t['name']} | – | not run | | | | |"); continue
        rule = ("yes" if t["p_holm"] < 0.05 else "no") if t["family"] == "R1" else \
            ("yes" if (t["p_holm"] < 0.05 and (t["lo"] > 0 if t["one_sided"] else True)) else "no")
        L_.append(f"| {t['name']} | {t['n_cells']} | {fmt(t)} | {t['p']:.3f} | {t['p_holm']:.3f} | {rule} | {fmt(t.get('sens'))} |")
    if r1:
        L_ += ["", f"**R1 holds:** {'yes' if any(t['p_holm'] < 0.05 for t in r1) else 'no'} "
               "(at least one off-diagonal cell with Holm p < 0.05)."]

    def matrix(title, fn, keys):
        out = ["", f"## {title}", "", "| text ↓ / facts → | EN | UR | SD |", "|:--|--|--|--|"]
        for M in LANGS:
            row = []
            for L in LANGS:
                kk = [k for k in keys if fn(k, M, L) is not None]
                row.append(f"{np.mean([boot.stat(fn(k, M, L))[0] for k in kk]):+.2f}" if kk else "–")
            out.append(f"| {M.upper()} | " + " | ".join(row) + " |")
        return out
    ok = lambda m, s, M: have(m, s, M)
    L_ += matrix("ρ matrix, pooled over unlearned cells (step 300)",
                 lambda c, M, L: rho_pp(c[0], c[1], M, L) if ok(c[0], c[1], M) else None, cells)
    for c in cells:
        L_ += matrix(f"ρ matrix, {MODEL_NAMES.get(c[0], c[0])} {c[1]}",
                     lambda k, M, L: rho_pp(k[0], k[1], M, L) if ok(k[0], k[1], M) else None, [c])
    for m in sorted(nevers):
        L_ += matrix(f"ρ matrix, {MODEL_NAMES.get(m, m)} never-taught (gold standard)",
                     lambda k, M, L: rho_pp(k, "never", M, L) if ok(k, "never", M) else None, [m])

    # dose curves (pooled over unlearned cells)
    steps = sorted({k[3] for k in acc if k[2]})
    L_ += ["", "## Dose: pooled ρ by step (unlearned cells)", "",
           "| text → facts | " + " | ".join(str(s) for s in steps) + " |", "|:--|" + "--|" * len(steps)]
    for M in LANGS:
        for L in LANGS:
            vals = []
            for s in steps:
                cc = [c for c in cells if have(c[0], c[1], M, s)]
                vals.append(f"{np.mean([boot.stat(rho_pp(c[0], c[1], M, L, s))[0] for c in cc]):+.2f}" if cc else "–")
            L_.append(f"| {M.upper()} → {L.upper()} | " + " | ".join(vals) + " |")

    # retain and raw accuracies at step 300
    L_ += ["", "## Raw accuracy, step 0 → step 300 (forget / retain / control); ⚠ retain < 0.85 × before", "",
           "| model | start | text | EN | UR | SD |", "|:--|:--|:--|--|--|--|"]

    def frc(model, start, M, L, step):
        d = mean_pp(acc[(model, start, M, step)][L])
        return [np.mean([v for p, v in d.items() if p[0] == s]) for s in ("forget", "retain", "control")]
    for m in models:
        for s in (*METHODS, "never"):
            if (m, s, None, 0) not in acc:
                continue
            for M in LANGS:
                if not have(m, s, M):
                    continue
                cols = []
                for L in LANGS:
                    b, a = frc(m, s, None, L, 0), frc(m, s, M, L, 300)
                    flag = " ⚠" if a[1] < 0.85 * b[1] else ""
                    cols.append(f"{b[0]:.2f}→{a[0]:.2f} / {b[1]:.2f}→{a[1]:.2f}{flag} / {b[2]:.2f}→{a[2]:.2f}")
                L_.append(f"| {MODEL_NAMES.get(m, m)} | {s} | {M.upper()} | " + " | ".join(cols) + " |")

    rep = {k: v for k, v in meta.items() if len(k) == 3}
    if rep:
        worst = max(abs(a - b) for v in rep.values() for a, b in v.values())
        L_ += ["", f"Re-created unlearned models vs v1 originals: largest absolute difference {worst:.3f} "
               f"(rule: > 0.02 is logged)."]
    text = "\n".join(L_) + "\n"
    (ROOT / "reports" / "relearn_results.md").write_text(text, encoding="utf8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
