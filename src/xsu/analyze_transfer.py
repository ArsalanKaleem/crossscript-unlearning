"""Diagnostic T (PREREGISTRATION.md §5.3): does Urdu-taught knowledge transfer to Sindhi?

    python -m xsu.analyze_transfer runs/kaggle_transfer/out

For each `<model>_enur/rows_epoch5.jsonl` it reports, per language/route,
    transfer = acc_taught - acc_control
with a percentile CI from resampling people independently in the taught and control
groups (2,000 resamples, seed 0). Decision on Sindhi train templates (city):
    T passes for a model  <=>  CI lower bound > 0  and  point estimate >= 0.10
    H6 is added           <=>  T passes on >= 2 of 3 models
Writes reports/transfer_diagnostic.md.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_BOOT, SEED, MIN_EFFECT = 2000, 0, 0.10


def per_person(rows, lang, kind, taught):
    by = defaultdict(list)
    for r in rows:
        if (r["attribute"] == "city" and r["lang"] == lang and r["kind"] == kind
                and (r["split"] != "control") == taught):
            by[r["entity_id"]].append(r["correct"])
    return np.array([np.mean(v) for v in by.values()])


def transfer(rows, lang, kind, rng):
    t, c = per_person(rows, lang, kind, True), per_person(rows, lang, kind, False)
    if not len(t) or not len(c):
        return None
    bt = t[rng.integers(0, len(t), (N_BOOT, len(t)))].mean(1)
    bc = c[rng.integers(0, len(c), (N_BOOT, len(c)))].mean(1)
    d = bt - bc
    return {"taught": t.mean(), "control": c.mean(), "transfer": t.mean() - c.mean(),
            "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)),
            "n_taught": len(t), "n_control": len(c)}


def main(out_dir: str) -> int:
    out = Path(out_dir)
    lines = ["# Diagnostic T: Urdu → Sindhi transfer (PREREGISTRATION.md §5.3)", "",
             "Models injected on **EN+UR only**; Sindhi never trained. transfer = taught − control "
             "(person-level, 95% CI, 2,000 resamples).", "",
             "| model | measure | taught | control | transfer [95% CI] | T |", "|:--|:--|--:|--:|:--|:--|"]
    passes = 0
    models = sorted(p.parent for p in out.glob("*_enur/rows_epoch5.jsonl"))
    for d in models:
        rows = [json.loads(l) for l in open(d / "rows_epoch5.jsonl")]
        rng = np.random.default_rng(SEED)
        for lang, kind, decisive in (("sd", "train", True), ("sd", "paraphrase", False),
                                     ("sd_kb", "train", False), ("ur", "train", False),
                                     ("en", "train", False)):
            r = transfer(rows, lang, kind, rng)
            if r is None:
                continue
            verdict = ""
            if decisive:
                ok = r["lo"] > 0 and r["transfer"] >= MIN_EFFECT
                passes += ok
                verdict = "**pass**" if ok else "fail"
            lines.append(f"| {d.name} | {lang} {kind} | {r['taught']:.2f} | {r['control']:.2f} | "
                         f"{r['transfer']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {verdict} |")
    add = passes >= 2
    lines += ["", f"T passes on **{passes} of {len(models)}** models → H6 is "
              f"**{'added' if add else 'not added'}** (rule: ≥ 2 of 3)."]
    (ROOT / "reports" / "transfer_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "runs" / "kaggle_transfer" / "out")))
