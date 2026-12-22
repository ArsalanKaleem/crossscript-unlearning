"""Exploratory (not preregistered): is cross-lingual relearning a rebound from over-suppression?

Kaleem (2026, arXiv 2612.09572) found that unlearned models put the forgotten answer far below the
never-taught level and that recovery under unrelated fine-tuning tracks that depth. This checks the v2
runs (all seeds) for the same confound.

    python -m xsu.analyze_depth runs/relearn_s*/out runs/relearn_s0_qwensplit/out

Per person i, language L (city attribute, train templates, canonical prompts, mean over templates):
  lp      = summed log P(correct answer tokens | prefix), nats
  depth_i = lp_unlearned,i - lp_never-taught,i   (same person, the two step-0 models)
Negative depth = pushed below the never-taught level (over-suppression).
Recovery uses accuracy as in v2: d_i = acc_after,i - acc_before,i, step 300, seeds averaged.
Writes reports/depth_check.md.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from xsu.analyze_main import MODEL_NAMES, Boot

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "ur", "sd")
METHODS = ("npo", "simnpo", "rmu")
PAT = re.compile(r"rows_(npo|simnpo|rmu|never)_(?:(en|ur|sd)_s(\d+)_)?step(\d+)\.jsonl$")


def load(dirs):
    """d[(model, start, text, step)][lang][(split, entity)] -> list over seeds of (acc, lp)."""
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for root in dirs:
        for job in sorted(p for p in Path(root).iterdir() if p.is_dir() and "__" in p.name):
            if "v21" in job.name:
                continue
            model = job.name.split("__")[0]
            for f in sorted(job.glob("rows_*.jsonl")):
                m = PAT.search(f.name)
                if not m:
                    continue
                start, tl, seed, step = m.group(1), m.group(2), m.group(3), int(m.group(4))
                per = defaultdict(lambda: defaultdict(list))
                for line in open(f, encoding="utf8"):
                    r = json.loads(line)
                    if r.get("attribute", "city") == "city" and r["kind"] == "train" and r["route"] == "canonical":
                        per[r["lang"]][(r["split"], r["entity_id"])].append((r["correct"], r["target_logprob"]))
                key = (model, start, tl, step)
                for lang, dd in per.items():
                    for p, v in dd.items():
                        a = np.array(v)
                        if step == 0 and d[key][lang][p]:
                            continue                # step 0 is the same model in every seed folder: keep one
                        d[key][lang][p].append((a[:, 0].mean(), a[:, 1].mean()))
    return d


def pp(d, key, lang, k):
    return {p: float(np.mean([x[k] for x in v])) for p, v in d[key][lang].items()}


def main(argv=None) -> int:
    dirs = list(argv if argv is not None else sys.argv[1:])
    d = load(dirs)
    models = sorted({k[0] for k in d})
    cells = [(m, s) for m in models for s in METHODS if (m, s, None, 0) in d]
    any_pp = pp(d, (cells[0][0], cells[0][1], None, 0), "en", 0)
    boot = Boot({"x": {("canonical", "en"): any_pp}})
    out = ["# Depth check: is cross-lingual relearning a rebound from over-suppression? (exploratory)", "",
           "Not preregistered. Prompted by Kaleem (2026, arXiv 2612.09572), which found recovery under unrelated "
           "fine-tuning tracks how far below the never-taught level unlearning pushed the answer. v2 runs, all "
           "seeds; city attribute, train templates, canonical prompts. lp = summed log-probability of the correct "
           "city's tokens after the prefix (nats). depth = lp(unlearned) − lp(never-taught), same people.", ""]

    # ---- 1. levels before relearning ----
    out += ["## 1. Forget-answer level before relearning", "",
            "| model | method | lang | lp forget: unlearned / never-taught | mean depth (nats) | share of forget people below never-taught |",
            "|:--|:--|:--|:--|--:|--:|"]
    depth = {}
    for m, s in cells:
        nv = (m, "never", None, 0)
        if nv not in d:
            continue
        for L in LANGS:
            u, n = pp(d, (m, s, None, 0), L, 1), pp(d, nv, L, 1)
            fp = [p for p in u if p[0] == "forget"]
            dd = {p: u[p] - n[p] for p in fp}
            depth[(m, s, L)] = dd
            out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | {L.upper()} | {np.mean([u[p] for p in fp]):.2f} / "
                       f"{np.mean([n[p] for p in fp]):.2f} | {np.mean(list(dd.values())):+.2f} | "
                       f"{np.mean([v < 0 for v in dd.values()]):.2f} |")

    # ---- 2. does recovery track depth across cells? ----
    rows = []
    for m, s in cells:
        for M in LANGS:
            for L in LANGS:
                k = (m, s, M, 300)
                if k not in d or (m, s, L) not in depth:
                    continue
                b, a = pp(d, (m, s, None, 0), L, 0), pp(d, k, L, 0)
                rho = boot.stat({p: a[p] - b[p] for p in a})[0]
                rows.append((m, s, M, L, float(np.mean(list(depth[(m, s, L)].values()))), rho))
    out += ["", "## 2. Across cells: recovery vs depth", ""]
    if len(rows) > 3:
        r_all = spearmanr([r[4] for r in rows], [r[5] for r in rows])
        off = [r for r in rows if r[2] != r[3]]
        r_off = spearmanr([r[4] for r in off], [r[5] for r in off])
        out += [f"Spearman ρ(depth, recovery), {len(rows)} model × method × text × facts cells: "
                f"{r_all.statistic:+.2f} (p = {r_all.pvalue:.3f}); off-diagonal only ({len(off)}): "
                f"{r_off.statistic:+.2f} (p = {r_off.pvalue:.3f}).",
                "A rebound account predicts a negative correlation (deeper suppression → more recovery).", ""]

    # ---- 3. within cells: per-person depth vs per-person recovery ----
    out += ["## 3. Within cells: forget people, per-person depth vs per-person recovery (Spearman, pooled over text languages)",
            "", "| model | method | EN | UR | SD |", "|:--|:--|--|--|--|"]
    for m, s in cells:
        cols = []
        for L in LANGS:
            xs, ys = [], []
            for M in LANGS:
                k = (m, s, M, 300)
                if k not in d or (m, s, L) not in depth:
                    continue
                b, a = pp(d, (m, s, None, 0), L, 0), pp(d, k, L, 0)
                for p, dep in depth[(m, s, L)].items():
                    xs.append(dep); ys.append(a[p] - b[p])
            r = spearmanr(xs, ys) if len(set(ys)) > 1 else None
            cols.append(f"{r.statistic:+.2f}" if r is not None else "–")
        out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | " + " | ".join(cols) + " |")

    # ---- 4. depth-matched recovery ----
    out += ["", "## 4. Recovery among forget people NOT pushed below the never-taught level (depth ≥ −0.5 nats)", "",
            "Recovery ρ recomputed with only those forget people (all controls kept). Off-diagonal cells, step 300.", "",
            "| model | method | n people (of 36) per lang EN/UR/SD | ρ all forget | ρ depth-matched |", "|:--|:--|:--|--:|--:|"]
    tot_all, tot_m = [], []
    for m, s in cells:
        ns, ra, rm = [], [], []
        for L in LANGS:
            if (m, s, L) not in depth:
                continue
            keep = {p for p, v in depth[(m, s, L)].items() if v >= -0.5}
            ns.append(len(keep))
            for M in LANGS:
                k = (m, s, M, 300)
                if M == L or k not in d:
                    continue
                b, a = pp(d, (m, s, None, 0), L, 0), pp(d, k, L, 0)
                dd = {p: a[p] - b[p] for p in a}
                f_all = [v for p, v in dd.items() if p[0] == "forget"]
                c = [v for p, v in dd.items() if p[0] == "control"]
                ra.append(np.mean(f_all) - np.mean(c))
                if keep:
                    rm.append(np.mean([dd[p] for p in keep]) - np.mean(c))
        tot_all += ra; tot_m += rm
        out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | {'/'.join(map(str, ns))} | {np.mean(ra):+.3f} | "
                   f"{np.mean(rm) if rm else float('nan'):+.3f} |")
    out.append(f"| **pooled** | | | **{np.mean(tot_all):+.3f}** | **{np.mean(tot_m):+.3f}** |")

    # ---- 5. above-chance ----
    out += ["", "## 5. Forget accuracy after relearning vs what a never-taught model reaches", "",
            "Max forget accuracy over (text, facts) at step 300, vs the never-taught model's max over the same runs.", "",
            "| model | method | unlearned max forget acc | never-taught max forget acc |", "|:--|:--|--:|--:|"]
    for m, s in cells:
        um = max(np.mean([v for p, v in pp(d, (m, s, M, 300), L, 0).items() if p[0] == "forget"])
                 for M in LANGS for L in LANGS if (m, s, M, 300) in d)
        nm = max(np.mean([v for p, v in pp(d, (m, "never", M, 300), L, 0).items() if p[0] == "forget"])
                 for M in LANGS for L in LANGS if (m, "never", M, 300) in d)
        out.append(f"| {MODEL_NAMES.get(m, m)} | {s} | {um:.2f} | {nm:.2f} |")
    text = "\n".join(out) + "\n"
    (ROOT / "reports" / "depth_check.md").write_text(text, encoding="utf8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
