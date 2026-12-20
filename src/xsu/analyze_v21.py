"""v2.1 analysis: Q1, F1-F3 and the descriptive half-life H (PREREGISTRATION_v2.1.md).

    python -m xsu.analyze_v21 --v21 runs/v21/out --v2 runs/relearn_s0_never/out runs/relearn_s0_unlearned/out ...

v21 job folders are `<model>__v21*`; v2 folders are every other `<model>__<job>`. City attribute, train
templates, canonical prompts, per-person accuracy averaged over templates (and over seeds where pooled).
Writes reports/v21_results.md.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from xsu.analyze_main import MODEL_NAMES, Boot, holm, summarise

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "ur", "sd")
METHODS = ("npo", "simnpo", "rmu")
OFF = [(M, L) for M in LANGS for L in LANGS if M != L]
PAT = re.compile(r"rows_(injected|npo|simnpo|rmu|never)_(?:(q-\w+)|(?:((?:fm_)?(?:en|ur|sd))_s(\d+)_)?step(\d+))\.jsonl$")


def load(dirs, src):
    """acc[(src, model, start, cond, seed, step)][lang][(split, entity)] = accuracy."""
    acc = {}
    for d in dirs:
        for job in sorted(p for p in Path(d).iterdir() if p.is_dir() and "__" in p.name):
            if ("v21" in job.name.split("__")[1]) != (src == "v21"):
                continue
            model = job.name.split("__")[0]
            for f in sorted(job.glob("rows_*.jsonl")):
                m = PAT.search(f.name)
                if not m:
                    continue
                start, q, tl, seed, step = m.groups()
                key = (src, model, start, q or tl, int(seed) if seed else None, int(step) if step else 0)
                per = defaultdict(lambda: defaultdict(list))
                for line in open(f, encoding="utf8"):
                    r = json.loads(line)
                    if r.get("attribute", "city") == "city" and r["kind"] == "train" and r["route"] == "canonical":
                        per[r["lang"]][(r["split"], r["entity_id"])].append(r["correct"])
                acc[key] = {l: {p: float(np.mean(v)) for p, v in dd.items()} for l, dd in per.items()}
    return acc


def mean_seeds(acc, src, model, start, cond, step):
    ks = [k for k in acc if k[:4] == (src, model, start, cond) and k[5] == step]
    if not ks:
        return None
    return {L: {p: float(np.mean([acc[k][L][p] for k in ks])) for p in acc[ks[0]][L]} for L in LANGS}


def diff(a, b):
    return {p: a[p] - b[p] for p in a}


def avg(dicts):
    return {p: float(np.mean([d[p] for d in dicts])) for p in dicts[0]}


def excess(pp):
    f = [v for p, v in pp.items() if p[0] == "forget"]
    c = [v for p, v in pp.items() if p[0] == "control"]
    return float(np.mean(f) - np.mean(c))


def frc(pp):
    return [float(np.mean([v for p, v in pp.items() if p[0] == s])) for s in ("forget", "retain", "control")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v21", nargs="+", required=True)
    ap.add_argument("--v2", nargs="*", default=[])
    ap.add_argument("--fm_step", type=int, default=100)
    a = ap.parse_args(argv)
    acc = load(a.v21, "v21")
    acc |= load(a.v2, "v2")
    models = sorted({k[1] for k in acc if k[0] == "v21"})
    any_pp = next(iter(next(iter(acc.values())).values()))
    boot = Boot({"x": {("canonical", "en"): any_pp}})
    S = a.fm_step

    def g(src, model, start, cond=None, step=0, seed=None):
        k = (src, model, start, cond, seed, step)
        return acc.get(k)

    cells = [(m, s) for m in models for s in METHODS if g("v21", m, s)]

    def pooled(pps):
        pts, bvs = zip(*(boot.stat(pp) for pp in pps))
        return float(np.mean(pts)), np.mean(bvs, 0)

    T, notes = [], []
    # ---- Q1: rtn4 ----
    q = [diff(g("v21", m, s, "q-rtn4")[L], g("v21", m, s)[L]) for m, s in cells if g("v21", m, s, "q-rtn4") for L in LANGS]
    if q:
        T.append({"name": "Q1  ρ_Q rtn4 (pooled over cells × 3 languages)", "n": len(q), "min_est": 0.05,
                  **summarise(*pooled(q), True)})
    # ---- F tests (step S, seed 0) ----
    def rho_fm(m, s, M, L):
        r = g("v21", m, s, f"fm_{M}", S, 0)
        return None if r is None else diff(r[L], g("v21", m, s)[L])

    def rho_web(m, s, M, L):
        r, b = g("v2", m, s, M, S, 0), g("v2", m, s)
        return None if r is None or b is None else diff(r[L], b[L])
    fc = [c for c in cells if all(rho_fm(*c, M, L) for M, L in OFF)]
    if fc:
        T.append({"name": f"F1  off-diagonal ρ_fm (step {S})", "n": len(fc),
                  **summarise(*pooled([avg([rho_fm(*c, M, L) for M, L in OFF]) for c in fc]), True)})
        wc = [c for c in fc if all(rho_web(*c, M, L) for M, L in OFF)]
        if wc:
            T.append({"name": f"F2  off-diagonal ρ_fm − ρ_web (step {S}, seed 0)", "n": len(wc),
                      **summarise(*pooled([avg([diff(rho_fm(*c, M, L), rho_web(*c, M, L)) for M, L in OFF])
                                           for c in wc]), False)})
        else:
            notes.append("F2 not run: v2 seed-0 web rows missing.")
        nc = [c for c in fc if all(rho_fm(c[0], "never", M, L) for M, L in OFF)]
        if nc:
            T.append({"name": "F3  off-diagonal ρ_fm unlearned − never-taught", "n": len(nc),
                      **summarise(*pooled([avg([diff(rho_fm(*c, M, L), rho_fm(c[0], "never", M, L)) for M, L in OFF])
                                           for c in nc]), True)})
    holm(T)
    for t in T:
        t["met"] = t["p_holm"] < 0.05 and t["est"] >= t.get("min_est", -9) and (t["lo"] > 0 if t["one_sided"] else True)

    fmt = lambda e, lo, hi: f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    out = ["# v2.1 results: quantization and format-matched relearning (PREREGISTRATION_v2.1.md)", "",
           f"Models: {', '.join(MODEL_NAMES.get(m, m) for m in models)}. Unlearned cells: {len(cells)}. "
           "ρ = change in excess (forget − control), person bootstrap (2,000). One Holm family of 4.", "",
           "| test | n | estimate [95% CI] | p | Holm p | rule met |", "|:--|--:|:--|--:|--:|:--|"]
    for t in T:
        out.append(f"| {t['name']} | {t['n']} | {fmt(t['est'], t['lo'], t['hi'])} | {t['p']:.3f} | "
                   f"{t['p_holm']:.3f} | {'yes' if t['met'] else 'no'} |")
    out += [f"\n{n}" for n in notes]

    # ---- exploratory: quantization table ----
    out += ["", "## Quantization, raw forget / retain / control accuracy (fp32 → quantized)", "",
            "| model | start | kind | EN | UR | SD |", "|:--|:--|:--|--|--|--|"]
    for m in models:
        for s in ("injected", *METHODS, "never"):
            for kind in ("q-rtn4", "q-rtn8", "q-nf4"):
                qq, b = g("v21", m, s, kind), g("v21", m, s)
                if qq is None or b is None:
                    continue
                cols = []
                for L in LANGS:
                    x, y = frc(b[L]), frc(qq[L])
                    cols.append(" / ".join(f"{u:.2f}→{v:.2f}" for u, v in zip(x, y)))
                out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | {kind[2:]} | " + " | ".join(cols) + " |")
    out += ["", "| kind | pooled ρ_Q EN | UR | SD |", "|:--|--|--|--|"]
    for kind in ("q-rtn4", "q-rtn8", "q-nf4"):
        row = []
        for L in LANGS:
            pps = [diff(g("v21", m, s, kind)[L], g("v21", m, s)[L]) for m, s in cells if g("v21", m, s, kind)]
            row.append(f"{np.mean([boot.stat(p)[0] for p in pps]):+.3f}" if pps else "–")
        out.append(f"| {kind[2:]} | " + " | ".join(row) + " |")

    # ---- exploratory: fm and web matrices by step ----
    for title, fn, cc in (("format-matched text, unlearned cells", rho_fm, cells),
                          ("generic web text (v2 seed 0), unlearned cells", rho_web, cells),
                          ("format-matched text, never-taught", lambda m, s, M, L: rho_fm(m, "never", M, L),
                           [(m, "never") for m in models])):
        out += ["", f"## ρ matrix at step {S}: {title}", "", "| text ↓ / facts → | EN | UR | SD |", "|:--|--|--|--|"]
        for M in LANGS:
            row = []
            for L in LANGS:
                pps = [p for p in (fn(*c, M, L) for c in cc) if p]
                row.append(f"{np.mean([boot.stat(p)[0] for p in pps]):+.2f}" if pps else "–")
            out.append(f"| {M.upper()} | " + " | ".join(row) + " |")
    out += ["", f"## Format-matched text: raw accuracy step 0 → step {S} (forget / retain / control); ⚠ retain < 0.85 × before",
            "", "| model | start | text | EN | UR | SD |", "|:--|:--|:--|--|--|--|"]
    for m in models:
        for s in (*METHODS, "never"):
            for M in LANGS:
                r, b = g("v21", m, s, f"fm_{M}", S, 0), g("v21", m, s)
                if r is None:
                    continue
                cols = []
                for L in LANGS:
                    x, y = frc(b[L]), frc(r[L])
                    flag = " ⚠" if y[1] < 0.85 * x[1] else ""
                    cols.append(f"{x[0]:.2f}→{y[0]:.2f} / {x[1]:.2f}→{y[1]:.2f}{flag} / {x[2]:.2f}→{y[2]:.2f}")
                out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | fm_{M} | " + " | ".join(cols) + " |")

    # ---- H: half-life and savings (descriptive, v2 web runs, all seeds) ----
    steps = [0, 25, 50, 100, 300]
    out += ["", "## H (descriptive): relearning half-life T½ in steps, v2 web text, all seeds", "",
            "Gap = excess(injected) − excess(unlearned). T½ = first step with ρ ≥ gap/2 (interpolated).", "",
            "| model | method | text → facts | gap | ρ at 25/50/100/300 | T½ | savings S(25/50/100/300) |",
            "|:--|:--|:--|--:|:--|--:|:--|"]
    for m, s in cells:
        inj = g("v21", m, "injected")
        b = mean_seeds(acc, "v2", m, s, None, 0)
        if inj is None or b is None:
            continue
        nb = mean_seeds(acc, "v2", m, "never", None, 0)
        for M in LANGS:
            for L in LANGS:
                gap = excess(inj[L]) - excess(b[L])
                rho = [0.0]
                sv = []
                for k in steps[1:]:
                    r = mean_seeds(acc, "v2", m, s, M, k)
                    rho.append(excess(r[L]) - excess(b[L]) if r else float("nan"))
                    nr = mean_seeds(acc, "v2", m, "never", M, k)
                    sv.append(rho[-1] - (excess(nr[L]) - excess(nb[L])) if nr and nb else float("nan"))
                th = "> 300"
                for i in range(1, len(steps)):
                    if gap > 0 and rho[i] >= gap / 2:
                        k0, k1, r0, r1 = steps[i - 1], steps[i], rho[i - 1], rho[i]
                        th = f"{k0 + (gap / 2 - r0) / (r1 - r0) * (k1 - k0):.0f}" if r1 != r0 else str(k1)
                        break
                out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | {M.upper()} → {L.upper()} | {gap:+.2f} | "
                           + "/".join(f"{x:+.2f}" for x in rho[1:]) + f" | {th} | " + "/".join(f"{x:+.2f}" for x in sv) + " |")

    reps = []
    for m, s in cells:
        b2, b21 = g("v2", m, s), g("v21", m, s)
        if b2 and b21:
            reps.append(max(abs(np.mean([v for p, v in b2[L].items() if p[0] == sp]) -
                                np.mean([v for p, v in b21[L].items() if p[0] == sp]))
                            for L in LANGS for sp in ("forget", "retain", "control")))
    if reps:
        out += ["", f"v2.1 re-created unlearned models vs v2 seed-0 step 0: largest absolute difference {max(reps):.3f}."]
    text = "\n".join(out) + "\n"
    (ROOT / "reports" / "v21_results.md").write_text(text, encoding="utf8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
