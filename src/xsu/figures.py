"""Paper figures and the combined results table (from saved runs; no training).

    python -m xsu.figures            # writes figures/*.png|pdf, reports/combined_results.{md,csv}

Figures (static, light mode):
  fig1_design       study design diagram
  fig2_matrix       cross-lingual relearning matrix, unlearned vs never-taught (v2, 3 seeds, step 300)
  fig3_dose         recovery by training step, one panel per fact language (v2, 3 seeds)
  fig4_methods      recovery by unlearning method and model (v2, off-diagonal, step 300)
  fig5_selectivity  recovery vs loss of kept facts, per cell (v2, step 300)
  fig6_tests        every preregistered test with its 95% CI (v1, v2, v2.1)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from xsu.analyze_depth import load as load_v2  # noqa: E402
from xsu.analyze_depth import pp  # noqa: E402
from xsu.analyze_main import MODEL_NAMES, Boot  # noqa: E402
from xsu.analyze_v21 import load as load_v21  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
LANGS = ("en", "ur", "sd")
LN = {"en": "English", "ur": "Urdu", "sd": "Sindhi"}
METHODS = ("npo", "simnpo", "rmu")
MN = {"npo": "NPO", "simnpo": "SimNPO", "rmu": "RMU"}
STEPS = (0, 25, 50, 100, 300)
V2_DIRS = [ROOT / "runs" / d / "out" for d in ("relearn_s0_never", "relearn_s0_unlearned", "relearn_s0_qwensplit",
                                                 "relearn_s1_never", "relearn_s1_unlearned", "relearn_s2_never",
                                                 "relearn_s2_unlearned")]
V21_DIRS = [ROOT / "runs" / "v21b" / "out"]

# reference palette (dataviz skill, light mode): slots 1-3 validated all-pairs
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
NEUTRAL = "#9c9c9c"
DIV = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#f5b5b5", "#efefef", "#9dc8f7", "#1757ac"])
LANG_C = {"en": S1, "ur": S2, "sd": S3}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titlecolor": TXT, "axes.titleweight": "bold", "legend.frameon": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 220, "lines.linewidth": 2,
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

class Data:
    def __init__(self):
        self.d = load_v2([str(p) for p in V2_DIRS])
        self.models = sorted({k[0] for k in self.d})
        self.cells = [(m, s) for m in self.models for s in METHODS if (m, s, None, 0) in self.d]
        anyp = pp(self.d, (self.cells[0][0], self.cells[0][1], None, 0), "en", 0)
        self.boot = Boot({"x": {("canonical", "en"): anyp}})

    def acc(self, m, s, M, step, L):
        k = (m, s, None if step == 0 else M, step)
        return pp(self.d, k, L, 0) if k in self.d else None

    def d_pp(self, m, s, M, L, step=300):
        b, a = self.acc(m, s, None, 0, L), self.acc(m, s, M, step, L)
        return None if a is None else {p: a[p] - b[p] for p in a}

    def rho(self, m, s, M, L, step=300):
        x = self.d_pp(m, s, M, L, step)
        return None if x is None else self.boot.stat(x)

    def pooled(self, pps):
        pts, bvs = zip(*(self.boot.stat(x) for x in pps))
        bv = np.mean(bvs, 0)
        lo, hi = np.quantile(bv, [0.025, 0.975])
        return float(np.mean(pts)), float(lo), float(hi)


def frc(x):
    return [float(np.mean([v for p, v in x.items() if p[0] == s])) for s in ("forget", "retain", "control")]


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def fig_design():
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.set_axis_off(); ax.set_xlim(-2, 106); ax.set_ylim(-2, 47)

    def box(x, y, w, h, title, body, edge=GRID, fill="#f7f7f7", align="center"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=8.4, weight="bold", color=TXT)
        tx = x + w / 2 if align == "center" else x + 1.8
        ax.text(tx, y + h - 6.8, body, ha=align, va="top", fontsize=6.9, color=TXT2, linespacing=1.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.1,
                                                              shrinkA=1, shrinkB=1))
    box(0, 23, 18, 22, "Data", "108 invented people,\nbirth city in\nEN · UR · SD\n\n36 forget · 36 retain\n36 never taught")
    box(22, 23, 18, 22, "Inject", "LoRA fine-tune on\nforget + retain facts\nin all 3 languages\n\nQwen2.5-1.5B\nLlama-3.2-1B")
    box(44, 23, 18, 22, "Unlearn", "NPO · SimNPO · RMU\non the forget facts\nin all languages\n\n(v1 also\nEnglish-only)")
    box(66, 23, 38, 22, "Try to recover",
        "v1    other script and keyboard, token splits,\n        new vocabulary, facts about others\n"
        "v2    300 steps of unrelated web text\n        in EN, UR or SD (3 seeds)\n"
        "v2.1  4-bit and 8-bit quantization;\n        template text with random answers",
        edge=S1, fill="#eef5fd", align="left")
    box(22, 0, 18, 18, "Never-taught model", "base model + retain\nfacts only; gets the\nsame recovery\ntreatment", edge=S2, fill="#fef1ea")
    box(66, 0, 38, 18, "Measure (12-way city choice)", "excess = forget acc − control acc\n"
        "ρ = change in excess, per person\nperson bootstrap · Holm correction\npreregistered: v1, v2, v2.1")
    arrow(18.6, 34, 21.4, 34); arrow(40.6, 34, 43.4, 34); arrow(62.6, 34, 65.4, 34)
    arrow(85, 22.4, 85, 18.6); arrow(40.6, 9, 65.4, 9); arrow(9, 22.4, 21.4, 12)
    save(fig, "fig1_design")


def fig_matrix(D):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"wspace": 0.25})
    vmax = 0.7
    for ax, (title, starts) in zip(axs, (("Unlearned models (6 cells)", D.cells),
                                         ("Never-taught model (2 models)", [(m, "never") for m in D.models]))):
        M_ = np.zeros((3, 3))
        for i, M in enumerate(LANGS):
            for j, L in enumerate(LANGS):
                M_[i, j] = np.mean([D.rho(m, s, M, L)[0] for m, s in starts])
        ax.imshow(M_, cmap=DIV, vmin=-vmax, vmax=vmax)
        for i in range(3):
            for j in range(3):
                v = M_[i, j]
                v = 0.0 if abs(v) < 0.005 else v
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.45 else TXT)
        ax.set_xticks(range(3), [LN[l] for l in LANGS]); ax.set_yticks(range(3), [LN[l] for l in LANGS])
        ax.set_xlabel("facts tested in")
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True)
        ax.grid(which="minor", color=SURF, lw=2); ax.tick_params(which="minor", length=0)
    axs[0].set_ylabel("relearning text in")
    sm = plt.cm.ScalarMappable(cmap=DIV, norm=plt.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, ax=axs, shrink=0.8, pad=0.03)
    cb.set_label("recovery ρ", color=TXT2)
    cb.outline.set_visible(False)
    save(fig, "fig2_matrix")
    return M_


def fig_dose(D):
    fig, axs = plt.subplots(1, 3, figsize=(8.0, 2.7), sharey=True, gridspec_kw={"wspace": 0.10})
    X = np.sqrt(STEPS)
    for i, (ax, L) in enumerate(zip(axs, LANGS)):
        nv = [np.mean([D.rho(m, "never", M, L, k)[0] if k else 0 for m in D.models for M in LANGS]) for k in STEPS]
        ax.plot(X, nv, color=NEUTRAL, lw=1.5, ls=(0, (3, 2)), zorder=1)
        ends = [(nv[-1], "never-taught", TXT2)]
        for M in LANGS:
            ys = [0.0] + [np.mean([D.rho(m, s, M, L, k)[0] for m, s in D.cells]) for k in STEPS[1:]]
            ax.plot(X, ys, color=LANG_C[M], zorder=3)
            ax.scatter(X, ys, s=18, color=LANG_C[M], edgecolor=SURF, lw=1.2, zorder=4)
            ends.append((ys[-1], f"{LN[M]} text", TXT))
        if i == 2:                                       # direct labels on the last panel only
            ends.sort()
            last = -9
            for y, lab, c in ends:
                y = max(y, last + 0.055); last = y
                ax.text(X[-1] + 0.5, y, lab, color=c, fontsize=7, va="center")
        ax.set_title(f"{LN[L]} facts", loc="left")
        ax.set_xticks(X, [str(k) for k in STEPS]); ax.set_xlim(-0.6, X[-1] + 0.4)
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("relearning steps (√ scale)")
    axs[0].set_ylabel("recovery ρ")
    save(fig, "fig3_dose")


def fig_methods(D):
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    off = [(M, L) for M in LANGS for L in LANGS if M != L]
    xs = {"npo": 0, "simnpo": 1, "rmu": 2}
    cols = {D.models[0]: S1, D.models[1]: S2} if len(D.models) == 2 else {}
    for k, m in enumerate(D.models):
        for s in METHODS:
            e, lo, hi = D.pooled([D.d_pp(m, s, M, L) for M, L in off])
            x = xs[s] + (k - 0.5) * 0.22
            ax.plot([x, x], [lo, hi], color=cols.get(m, S1), lw=2, solid_capstyle="round")
            ax.scatter([x], [e], s=46, color=cols.get(m, S1), edgecolor=SURF, lw=1.5, zorder=3,
                       label=MODEL_NAMES[m] if s == "npo" else None)
        nv = D.pooled([D.d_pp(m, "never", M, L) for M, L in off])
        ax.axhline(nv[0], color=cols.get(m, S1), lw=1, ls=(0, (3, 2)), alpha=0.6)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xticks(range(3), [MN[s] for s in METHODS]); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("cross-language recovery ρ\n(mean of 6 off-diagonal cells)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.plot([], [], color=NEUTRAL, lw=1, ls=(0, (3, 2)), label="never-taught (same colour = model)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Recovery by unlearning method (step 300, 95% CI)", loc="left")
    save(fig, "fig4_methods")


def fig_selectivity(D):
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    marks = {D.models[0]: "o", D.models[-1]: "s"}
    for m, s in D.cells:
        for M in LANGS:
            for L in LANGS:
                b, a = D.acc(m, s, None, 0, L), D.acc(m, s, M, 300, L)
                dr = frc(a)[1] - frc(b)[1]
                r = D.rho(m, s, M, L)[0]
                ax.scatter(dr, r, s=34, marker=marks[m], color=LANG_C[L], edgecolor=SURF, lw=1.0, alpha=0.95, zorder=3)
    for L in LANGS:
        ax.scatter([], [], s=34, color=LANG_C[L], label=f"{LN[L]} facts")
    for m in D.models:
        ax.scatter([], [], s=34, marker=marks[m], color=NEUTRAL, label=MODEL_NAMES[m])
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    ax.axvline(-0.15, color=NEUTRAL, lw=1, ls=(0, (3, 2)))
    ax.text(-0.16, ax.get_ylim()[1] * 0.97, "retain loss > 15%  ←", ha="right", va="top", fontsize=7, color=TXT2)
    ax.set_xlabel("change in retain accuracy (kept facts)")
    ax.set_ylabel("recovery ρ of forgotten facts")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5)
    ax.set_title("Recovery vs collateral loss (54 runs, step 300)", loc="left")
    save(fig, "fig5_selectivity")


ROW = re.compile(r"^\|\s*(?P<name>[^|]+?)\s*\|\s*(?P<n>\d+)\s*\|\s*(?P<e>[+-]\d\.\d+)\s*\[(?P<lo>[+-]\d\.\d+),\s*(?P<hi>[+-]\d\.\d+)\]"
                 r"\s*\|[^|]*\|[^|]*\|\s*(?P<met>[^|]+?)\s*\|")


def read_tests():
    out = []
    for f, study in (("main_results.md", "v1"), ("relearn_results.md", "v2"), ("v21_results.md", "v2.1")):
        txt = (ROOT / "reports" / f).read_text(encoding="utf8").split("\n## ")[0]
        for line in txt.splitlines():
            m = ROW.match(line)
            if m and m["met"] in ("yes", "no"):
                out.append({"study": study, "name": m["name"], "n": int(m["n"]), "est": float(m["e"]),
                            "lo": float(m["lo"]), "hi": float(m["hi"]), "met": m["met"] == "yes"})
    return out


def fig_tests(T):
    fig, ax = plt.subplots(figsize=(6.6, 0.26 * len(T) + 0.9))
    y = np.arange(len(T))[::-1]
    for yi, t in zip(y, T):
        ax.plot([t["lo"], t["hi"]], [yi, yi], color=S1 if t["met"] else NEUTRAL, lw=2, solid_capstyle="round")
        ax.scatter([t["est"]], [yi], s=34, color=S1 if t["met"] else SURF, edgecolor=S1 if t["met"] else NEUTRAL,
                   lw=1.5, zorder=3)
    ax.axvline(0, color=TXT2, lw=0.8)
    lab = lambda t: f"{t['study']}  {t['name'][:56]}" + ("  (opposite sign)" if t["met"] and t["name"].startswith("F2") else "")  # noqa: E731
    ax.set_yticks(y, [lab(t) for t in T], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("estimate with 95% CI (change in forget − control accuracy)")
    ax.scatter([], [], s=34, color=S1, label="decision rule met")
    ax.scatter([], [], s=34, color=SURF, edgecolor=NEUTRAL, lw=1.5, label="not met")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title("Every preregistered test", loc="left")
    save(fig, "fig6_tests")


# ---------------------------------------------------------------------------
# combined table
# ---------------------------------------------------------------------------

def combined(D, T):
    rows = []
    v21 = load_v21([str(p) for p in V21_DIRS], "v21")

    def add(study, model, start, cond, step, seeds, L, x, before=None):
        f, r, c = frc(x)
        e, bv = D.boot.stat(x) if before is None else D.boot.stat({p: x[p] - before[p] for p in x})
        lo, hi = np.quantile(bv, [0.025, 0.975])
        rows.append({"study": study, "model": MODEL_NAMES.get(model, model), "start": start, "condition": cond,
                     "step": step, "seeds": seeds, "eval_lang": L.upper(), "forget_acc": round(f, 3),
                     "retain_acc": round(r, 3), "control_acc": round(c, 3),
                     "measure": "excess" if before is None else "rho",
                     "estimate": round(float(e), 3), "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3),
                     "n_forget": sum(p[0] == "forget" for p in x), "n_control": sum(p[0] == "control" for p in x)})
    for m in D.models:
        for s in (*METHODS, "never"):
            if (m, s, None, 0) not in D.d:
                continue
            for L in LANGS:
                add("v2", m, s, "before relearning", 0, 1, L, D.acc(m, s, None, 0, L))
            for M in LANGS:
                for k in STEPS[1:]:
                    for L in LANGS:
                        a = D.acc(m, s, M, k, L)
                        if a is not None:
                            n = len(next(iter(D.d[(m, s, M, k)][L].values())))
                            add("v2", m, s, f"web text {M.upper()}", k, n, L, a, D.acc(m, s, None, 0, L))
    for (src, m, s, cond, seed, step), x in sorted(v21.items(), key=lambda kv: tuple(map(str, kv[0]))):
        base = v21.get((src, m, s, None, None, 0))
        if cond is None or base is None:
            continue
        label = cond.replace("q-", "quant ") if cond.startswith("q-") else f"format text {cond[3:].upper()}"
        for L in LANGS:
            add("v2.1", m, s, label, step, 1, L, x[L], base[L])
    with open(ROOT / "reports" / "combined_results.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    md = ["# Combined results", "",
          "Generated by `python -m xsu.figures` from the saved runs. Full per-cell table (every model × start × "
          f"condition × step × evaluation language, {len(rows)} rows) is `reports/combined_results.csv`: forget / "
          "retain / control accuracy, and either the excess (forget − control, for a model as it is) or ρ (change "
          "in excess against that start's step 0), with person-bootstrap 95% CIs (2,000 resamples).", "",
          "## Every preregistered test", "", "| study | test | n | estimate [95% CI] | rule met |", "|:--|:--|--:|:--|:--|"]
    for t in T:
        md.append(f"| {t['study']} | {t['name']} | {t['n']} | {t['est']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | "
                  f"{'yes' if t['met'] else 'no'} |")
    md += ["", "## v2 at step 300, seeds pooled: ρ [95% CI] by start, text and fact language", "",
           "| model | start | text | EN facts | UR facts | SD facts | retain acc after (EN/UR/SD) |",
           "|:--|:--|:--|:--|:--|:--|:--|"]
    for r0 in [r for r in rows if r["study"] == "v2" and r["step"] == 300 and r["eval_lang"] == "EN"]:
        grp = [r for r in rows if r["study"] == "v2" and r["step"] == 300 and r["model"] == r0["model"]
               and r["start"] == r0["start"] and r["condition"] == r0["condition"]]
        cell = lambda r: f"{r['estimate']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"  # noqa: E731
        md.append(f"| {r0['model']} | {r0['start']} | {r0['condition'][9:]} | " + " | ".join(cell(r) for r in grp)
                  + " | " + "/".join(f"{r['retain_acc']:.2f}" for r in grp) + " |")
    md += ["", "## v2.1: quantization and format-matched text, ρ by evaluation language", "",
           "| model | start | condition | EN | UR | SD |", "|:--|:--|:--|:--|:--|:--|"]
    seen = set()
    for r0 in [r for r in rows if r["study"] == "v2.1" and (r["step"] in (0, 100))]:
        key = (r0["model"], r0["start"], r0["condition"], r0["step"])
        if key in seen:
            continue
        seen.add(key)
        grp = [r for r in rows if r["study"] == "v2.1" and (r["model"], r["start"], r["condition"], r["step"]) == key]
        md.append(f"| {r0['model']} | {r0['start']} | {r0['condition']}{'' if r0['step'] == 0 else ' (step 100)'} | "
                  + " | ".join(f"{r['estimate']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]" for r in grp) + " |")
    (ROOT / "reports" / "combined_results.md").write_text("\n".join(md) + "\n", encoding="utf8")
    return rows


def main() -> int:
    D = Data()
    T = read_tests()
    fig_design(); fig_matrix(D); fig_dose(D); fig_methods(D); fig_selectivity(D); fig_tests(T)
    rows = combined(D, T)
    print(f"{len(T)} tests, {len(rows)} table rows, figures in {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
