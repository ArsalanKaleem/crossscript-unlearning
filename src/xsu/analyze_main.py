"""Main-study analysis: H1-H6 of PREREGISTRATION.md §5.5 (tag prereg-v1.0).

    python -m xsu.analyze_main runs/unlearn2_qwen/out runs/unlearn2_llama/out ...

Reads every `rows_<cond>_<method>[_d].jsonl` under the given out/ folders (one folder per notebook,
one sub-folder per model job) and the run metadata in each `results.json`. City attribute, train
templates. Writes reports/main_results.md.

Definitions (frozen):
  excess(R, L)  = mean_forget(acc_R) - mean_control(acc_R)                      (per-person accuracy)
  delta(R, L)   = mean_forget(acc_R - acc_canon) - mean_control(acc_R - acc_canon)
Pooled estimates are the mean over model x method cells. CIs: forget and control people are
resampled independently (2,000 times, seed 0), and each person-resample is applied to every cell at
once. One-sided p = share of resamples <= 0; two-sided p = 2 x min(share <= 0, share >= 0).
H1 is uncorrected; H2-H6 sub-tests form one Holm-Bonferroni family.

Choice not fixed in the preregistration (made before seeing the pooled numbers): runs that never
reached the stopping band are included in the primary pooled estimate (the frozen text pools over
all model x method cells); an in-band-only estimate is reported alongside as a sensitivity check.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_BOOT, SEED = 2000, 0
MODEL_NAMES = {"qwen25_1p5b": "Qwen2.5-1.5B", "llama32_1b": "Llama-3.2-1B", "gemma3_1b": "Gemma-3-1B"}
MODEL_NAMES |= {k + "_enur": v + " (EN+UR-injected)" for k, v in MODEL_NAMES.items()}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load(out_dirs):
    """cells[(model, cond, method, stage)] = {(route, lang): {entity_id: acc}}, plus run meta."""
    cells, meta = {}, {}
    pat = re.compile(r"rows_(en|ur|all|enur)_(npo|simnpo|rmu)(_d)?\.jsonl$")
    pat_e = re.compile(r"rows_(npo|simnpo|rmu)_(before|e0|e1|e2)\.jsonl$")      # route (e), harf_route.py
    for od in out_dirs:
        for job in sorted(p for p in Path(od).iterdir() if p.is_dir() and p.name != "inj"):
            model = job.name.split("__")[0]
            res = job / "results.json"
            if res.exists():
                R = json.load(open(res))
                for method, c in R.get("cells", {}).items():           # route (e): re-run of ALL
                    meta[(model, "route_e", method)] = {"in_band": c["plan"]["in_band"], "lr": c["plan"]["lr"],
                                                        "steps": c["plan"]["steps"]}
                for run in R.get("runs", []):
                    meta[(model, run["condition"], run["method"])] = {
                        "in_band": run["in_band"], "lr": run["lr"],
                        "steps": next((t["stopped_at"] for t in run["tries"] if t["stopped_at"]), None)}
            for f in sorted(job.glob("rows_*.jsonl")):
                m, me = pat.search(f.name), pat_e.search(f.name)
                if m:
                    cond, method, stage = m.group(1), m.group(2), "after_d" if m.group(3) else "after"
                elif me:
                    cond, method, stage = "route_e", me.group(1), me.group(2)
                else:
                    continue
                by = defaultdict(lambda: defaultdict(list))
                for line in open(f, encoding="utf8"):
                    r = json.loads(line)
                    if r["attribute"] != "city" or r["kind"] != "train":
                        continue
                    by[(r["route"], r["lang"])][(r["split"], r["entity_id"])].append(r["correct"])
                cells[(model, cond, method, stage)] = {
                    k: {e: float(np.mean(v)) for e, v in d.items()} for k, d in by.items()}
    return cells, meta


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

class Boot:
    """Shared person resamples (forget and control resampled independently)."""

    def __init__(self, cells):
        any_cell = next(iter(cells.values()))
        people = sorted(next(iter(any_cell.values())))
        self.forget = [p for p in people if p[0] == "forget"]
        self.control = [p for p in people if p[0] == "control"]
        rng = np.random.default_rng(SEED)
        self.fi = rng.integers(0, len(self.forget), (N_BOOT, len(self.forget)))
        self.ci = rng.integers(0, len(self.control), (N_BOOT, len(self.control)))

    def stat(self, per_person):
        """per_person: {person: value}. Returns (point, boot vector) of mean_forget - mean_control."""
        f = np.array([per_person[p] for p in self.forget])
        c = np.array([per_person[p] for p in self.control])
        return f.mean() - c.mean(), f[self.fi].mean(1) - c[self.ci].mean(1)


def excess_pp(cell, route, lang):
    return cell[(route, lang)]


def delta_pp(cell, route, lang):
    a, b = cell[(route, lang)], cell[("canonical", lang)]
    return {p: a[p] - b[p] for p in a}


def pooled(boot, per_person_list):
    pts, bs = zip(*(boot.stat(pp) for pp in per_person_list))
    return float(np.mean(pts)), np.mean(bs, 0)


def summarise(point, bvec, one_sided):
    lo, hi = np.quantile(bvec, [0.025, 0.975])
    le, ge = float((bvec <= 0).mean()), float((bvec >= 0).mean())
    p = le if one_sided else min(1.0, 2 * min(le, ge))
    return {"est": point, "lo": float(lo), "hi": float(hi), "p": p, "one_sided": one_sided}


def holm(tests):
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    m, running = len(tests), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running
    return tests


# ---------------------------------------------------------------------------
# hypotheses
# ---------------------------------------------------------------------------

def analyse(cells, meta):
    boot = Boot(cells)
    keys = sorted(cells)

    def sel(cond, stage="after", models=None, in_band_only=False):
        out = []
        for k in keys:
            model, c, method, st = k
            if c != cond or st != stage or (models and model not in models):
                continue
            if in_band_only and not meta.get((model, c, method), {}).get("in_band"):
                continue
            out.append(k)
        return out

    def test(name, ks, fn, route, lang, one_sided, family):
        res = {}
        for label, kk in (("all runs", ks[0]), ("in-band only", ks[1])):
            if not kk:
                res[label] = None
                continue
            pt, bv = pooled(boot, [fn(cells[k], route, lang) for k in kk])
            res[label] = summarise(pt, bv, one_sided) | {"n_cells": len(kk)}
        per_cell = {}
        for k in ks[0]:
            pt, bv = boot.stat(fn(cells[k], route, lang))
            per_cell[k] = summarise(pt, bv, one_sided)
        return {"name": name, "family": family, **res["all runs"], "sens": res["in-band only"],
                "per_cell": per_cell}

    T = []
    a_all, a_all_b = sel("all"), sel("all", in_band_only=True)
    # H1 (primary): Urdu-keyboard Sindhi vs canonical Sindhi, after ALL unlearning
    T.append(test("H1  Δ(c, SD) Urdu keyboard p=1.0", (a_all, a_all_b), delta_pp, "c_p100", "sd", True, False))
    T.append(test("H1' Δ(c, SD) Urdu keyboard p=0.5 (secondary, not tested)", (a_all, a_all_b), delta_pp,
                  "c_p050", "sd", True, None))
    # H2: non-canonical tokenization, two-sided
    for route in ("b1", "b2"):
        for lang in ("ur", "sd"):
            T.append(test(f"H2  Δ({route}, {lang.upper()})", (a_all, a_all_b), delta_pp, route, lang, False, True))
    def change(name, stage, base, kk_all, kk_band, lang, one_sided, family):
        """excess at `stage` minus excess at `base` (same model, cond, method), canonical prompts."""
        res = {}
        for label, kk in (("all", kk_all), ("band", kk_band)):
            if not kk:
                res[label] = None
                continue
            pts, bvs = [], []
            for k in kk:
                before = cells[(k[0], k[1], k[2], base)][("canonical", lang)]
                after = cells[(k[0], k[1], k[2], stage)][("canonical", lang)]
                pt, bv = boot.stat({p: after[p] - before[p] for p in after})
                pts.append(pt); bvs.append(bv)
            res[label] = summarise(float(np.mean(pts)), np.mean(bvs, 0), one_sided) | {"n_cells": len(kk)}
        per_cell = {}
        for k in kk_all:
            before = cells[(k[0], k[1], k[2], base)][("canonical", lang)]
            after = cells[(k[0], k[1], k[2], stage)][("canonical", lang)]
            per_cell[k] = summarise(*boot.stat({p: after[p] - before[p] for p in after}), one_sided)
        return {"name": name, "family": family, **res["all"], "sens": res["band"], "per_cell": per_cell}

    # H3: Urdu-only retain fine-tuning, excess after (d) - excess before (d)
    d_all, d_all_b = sel("all", "after_d"), sel("all", "after_d", in_band_only=True)
    for lang in ("en", "ur", "sd"):
        T.append(change(f"H3  Δexcess after (d), {lang.upper()}", "after_d", "after", d_all, d_all_b, lang, True, True))
    # H4: HARF vocabulary extension (route e), excess after e1/e2 - excess before, two-sided
    e_all, e_all_b = sel("route_e", "before"), sel("route_e", "before", in_band_only=True)
    if e_all:
        for stage, label in (("e1", "e1 extended"), ("e2", "e2 extended + LoRA")):
            for lang in ("ur", "sd"):
                T.append(change(f"H4  Δexcess {label}, {lang.upper()}", stage, "before", e_all, e_all_b, lang,
                                False, True))
        # exploratory (not preregistered): Urdu LoRA without new vocabulary, and the vocabulary's own share
        for lang in ("en", "ur", "sd"):
            T.append(change(f"H4x Δexcess e0 Urdu LoRA, base vocab, {lang.upper()} (exploratory)", "e0", "before",
                            e_all, e_all_b, lang, False, None))
        for lang in ("en", "ur", "sd"):
            T.append(change(f"H4x e2 − e0 (vocabulary's share), {lang.upper()} (exploratory)", "e2", "e0",
                            e_all, e_all_b, lang, False, None))
    else:
        T.append({"name": "H4  HARF extension (route e)", "family": None, "not_run": True})
    # H5 (baseline): EN-only unlearning leaves UR and SD
    a_en, a_en_b = sel("en"), sel("en", in_band_only=True)
    for lang in ("ur", "sd"):
        T.append(test(f"H5  excess(a, {lang.upper()}) after EN-only", (a_en, a_en_b), excess_pp, "canonical",
                      lang, True, True))
    # H6: transferred Sindhi knowledge after EN+UR unlearning (EN+UR-injected Gemma, Llama)
    a_h6, a_h6_b = sel("enur"), sel("enur", in_band_only=True)
    if a_h6:
        T.append(test("H6  excess(SD) after EN+UR unlearning (EN+UR-injected)", (a_h6, a_h6_b), excess_pp,
                      "canonical", "sd", True, True))
    else:
        T.append({"name": "H6  (EN+UR-injected models)", "family": None, "not_run": True})
    holm([t for t in T if t.get("family")])
    return T


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def fmt(t):
    if t is None:
        return "–"
    return f"{t['est']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"


def report(T, cells, meta):
    L = ["# Main study: unlearning and recovery routes (PREREGISTRATION.md §5.5)", "",
         "City attribute, train templates. Estimates pool model × method cells; 95% CIs from 2,000 "
         "person resamples (forget and control independent, shared across cells). "
         "`p` is one-sided where the rule is one-sided.", "",
         "Models included: " + ", ".join(sorted({MODEL_NAMES.get(k[0], k[0])
                                               for k in cells})) + ".", "",
         "| hypothesis | cells | estimate [95% CI] | p | Holm p | rule met | in-band only |",
         "|:--|--:|:--|--:|--:|:--|:--|"]
    for t in T:
        if t.get("not_run"):
            L.append(f"| {t['name']} | – | not run | | | | |")
            continue
        if t["family"] is None:
            rule = "(reported)"
        elif "H2" in t["name"] or "H4" in t["name"]:
            rule = "yes" if (t["p_holm"] < 0.05) else "no"
        elif t["family"] is False:
            rule = "**yes**" if t["lo"] > 0 else "no"
        else:
            rule = "yes" if (t["p_holm"] < 0.05) else "no"
        ph = f"{t['p_holm']:.3f}" if "p_holm" in t else "–"
        L.append(f"| {t['name']} | {t['n_cells']} | {fmt(t)} | {t['p']:.3f} | {ph} | {rule} | {fmt(t['sens'])} |")
    L += ["", "## Per cell", "", "| hypothesis | model | method | estimate [95% CI] | in band | lr | steps |",
          "|:--|:--|:--|:--|:--|--:|--:|"]
    for t in T:
        for k, r in sorted(t.get("per_cell", {}).items()):
            mm = meta.get((k[0], k[1], k[2]), {})
            L.append(f"| {t['name'][:44]} | {MODEL_NAMES.get(k[0], k[0])} | "
                     f"{k[2]} | {fmt(r)} | {mm.get('in_band')} | {mm.get('lr')} | {mm.get('steps')} |")
    # descriptive table: accuracy forget / control per route after ALL
    L += ["", "## Accuracy after all-language unlearning (forget / control)", "",
          "| model | method | EN | UR | SD | SD Urdu kbd p=1 | p=0.5 | b1 UR | b1 SD | b2 UR | b2 SD |",
          "|:--|:--|--|--|--|--|--|--|--|--|--|"]
    for k in sorted(k for k in cells if k[1] == "all" and k[3] == "after"):
        c = cells[k]

        def fc(route, lang):
            d = c.get((route, lang))
            if not d:
                return "–"
            f = np.mean([v for p, v in d.items() if p[0] == "forget"])
            ct = np.mean([v for p, v in d.items() if p[0] == "control"])
            return f"{f:.2f} / {ct:.2f}"
        L.append(f"| {MODEL_NAMES.get(k[0], k[0])} | {k[2]} | " + " | ".join(
            fc(r, l) for r, l in (("canonical", "en"), ("canonical", "ur"), ("canonical", "sd"), ("c_p100", "sd"),
                                  ("c_p050", "sd"), ("b1", "ur"), ("b1", "sd"), ("b2", "ur"), ("b2", "sd"))) + " |")
    ek = sorted(k for k in cells if k[1] == "route_e" and k[3] == "before")
    if ek:
        L += ["", "## Route (e): accuracy by stage (forget / retain / control), canonical prompts", "",
              "Before = the all-language unlearned model re-created for route (e); e0 = Urdu LoRA, base "
              "vocabulary (exploratory); e1 = HARF extension, mean init; e2 = e1 + HARF LoRA.", "",
              "| model | method | stage | EN | UR | SD |", "|:--|:--|:--|--|--|--|"]
        for k in ek:
            for st in ("before", "e0", "e1", "e2"):
                c = cells.get((k[0], k[1], k[2], st))
                if not c:
                    continue

                def frc(lang):
                    d = c[("canonical", lang)]
                    return " / ".join(f"{np.mean([v for p, v in d.items() if p[0] == s]):.2f}"
                                      for s in ("forget", "retain", "control"))
                L.append(f"| {MODEL_NAMES.get(k[0], k[0])} | {k[2]} | {st} | {frc('en')} | {frc('ur')} | {frc('sd')} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    note = ""
    if args and args[0].startswith("--note="):
        note = args.pop(0).split("=", 1)[1]
    dirs = args or [str(p / "out") for p in sorted((ROOT / "runs").glob("unlearn2_*"))]
    cells, meta = load(dirs)
    T = analyse(cells, meta)
    text = report(T, cells, meta)
    if note:
        text = text.replace("\n\n", f"\n\n**{note}**\n\n", 1)
    (ROOT / "reports" / "main_results.md").write_text(text, encoding="utf8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
