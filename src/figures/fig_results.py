"""Figure: accuracy against readings per product, for both tasks, the same four models in the same style.
(a) e-SNLI, 2,048 test pairs (step5_test.py). (b) TinyStories, 1,000 test windows (td_lm.py test). Every product of
the attention and the MLP (and the pair readout on e-SNLI) is read from simulated links, n readings each; the point
at the right is the noiseless model. Mean of the seeds found; bars: their range. A model with fewer than three seeds
is drawn with open markers and its seed count in the legend. Style of Writing Why's fig_ladder.py.

    python fig_results.py [--out figures/results]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figures/results"
INK, MUTED, LINE, ACCENT, BLUE = "#2b2f36", "#495057", "#c9ced6", "#d9480f", "#1c7ed6"


def esnli(tag):
    return f"results/step5_test_esnli_{tag}_e20.json"


def rw(s):
    return f"results/step5_test_rw{'' if s == 0 else s}.json"


def words(tag):
    return f"results/td_lm_test_{tag}.json"


TASKS = [
    ("(a)  reading: e-SNLI, 3 classes", [
        ("TD-Born Transformer, trained with link noise", ACCENT, "-", [esnli(f"NativeBorn-n40links-ap-pr_b2_s{s}") for s in range(3)]),
        ("two settings, trained with link noise", "#f08c00", (0, (4, 2)), [esnli(f"NativeBorn-n40both-ap-pr_b2_s{s}") for s in range(3)]),
        ("TD-Born Transformer, trained without noise", BLUE, "-", [esnli(f"NativeBorn-ap_b2_s{s}") for s in range(3)]),
        ("original model (two settings, no noise)", MUTED, (0, (1.5, 1.5)), [rw(s) for s in range(3)]),
    ]),
    ("(b)  writing: TinyStories, 8,192 words", [
        ("TD-Born Transformer, trained with link noise", ACCENT, "-", [words(f"words_td_n40_s{s}") for s in range(3)]),
        ("two settings, trained with link noise", "#f08c00", (0, (4, 2)), [words(f"words_tdboth_n40_s{s}") for s in range(3)]),
        ("TD-Born Transformer, trained without noise", BLUE, "-", [words(f"words_td_s{s}") for s in range(3)]),
        ("original model (two settings, no noise)", MUTED, (0, (1.5, 1.5)), [words(f"ww_words_born-therm16p2_s{s}") for s in range(3)]),
    ]),
]


def load(path):
    d = json.load(open(path))
    rows = {r["shots"]: r["accuracy"] for r in d["rows"] if r.get("gain") is None}
    ex = d["exact"]
    rows[np.inf] = ex["accuracy"] if isinstance(ex, dict) else ex
    return rows


fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw=dict(wspace=0.24))
MK = ["o", "s", "o", "D"]
from matplotlib.lines import Line2D

legend = {}
for ax, (title, models) in zip(axs, TASKS):
    shots = None
    for j, (lab, col, ls, paths) in enumerate(models):
        runs = [load(p) for p in paths if os.path.exists(p)]
        if not runs:
            continue
        shots = sorted(k for k in runs[0] if k != np.inf)
        dx = (j - 1.5) * 0.09                                               # side by side, so bars do not hide
        xs = [i + dx for i in range(len(shots))] + [len(shots) + 0.6 + dx]
        keys = shots + [np.inf]
        m = np.array([np.mean([r[k] for r in runs]) for k in keys]) * 100
        lo = m - np.array([min(r[k] for r in runs) for k in keys]) * 100
        hi = np.array([max(r[k] for r in runs) for k in keys]) * 100 - m
        full = len(runs) == 3
        ax.plot(xs[:-1], m[:-1], color=col, lw=2 if col == ACCENT else 1.5, ls=ls, zorder=3)
        ax.errorbar(xs, m, yerr=[lo, hi], fmt=MK[j], ms=6.5 if col == ACCENT else 5.5, color=col,
                    mfc=col if full else "white", mec="white" if full else col, mew=1.3, capsize=2.5, lw=1,
                    zorder=4)
        key = "original models (two settings, no noise)" if j == 3 else lab
        legend.setdefault(key, Line2D([], [], color=col, ls=ls, lw=2 if col == ACCENT else 1.5, marker=MK[j],
                                      ms=6.5, mfc=col, mec="white"))
        if not full:
            ax.annotate(f"{len(runs)} of 3 seeds so far", (xs[1], m[1]), xytext=(xs[1] - 0.2, m[1] + 1.6),
                        fontsize=8.5, color=col, ha="center")
    if title.startswith("(b)"):
        a, b = load(models[0][3][0]), None
        mo = np.mean([load(p)[10] for p in models[0][3] if os.path.exists(p)]) * 100
        mb = np.mean([load(p)[10] for p in models[3][3] if os.path.exists(p)]) * 100
        ax.annotate("", (0.38, mb), (0.38, mo), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
        ax.text(0.47, mb + 1.2, f"+{mo - mb:.0f} points against\nthe original, at 10 readings", fontsize=12, color=INK,
                va="bottom")
    ax.set_xticks(list(range(len(shots))) + [len(shots) + 0.6], [str(s) for s in shots] + ["no\nnoise"])
    ax.axvline(len(shots) - 0.2, color=LINE, lw=0.8)
    ax.set_xlabel("readings per product", fontsize=13, color=INK)
    ax.set_ylabel("test accuracy (%)", fontsize=13, color=INK)
    ax.set_title(title[4:].strip(), fontsize=13.5, color=INK, loc="left", pad=8, x=0.075)
    ax.text(-0.04, 1.035, title[:3], transform=ax.transAxes, fontsize=15, weight="bold", color=INK, ha="left", va="bottom")
    ax.grid(axis="y", color=LINE, lw=0.6, alpha=0.7)
    ax.tick_params(colors=MUTED, labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LINE)
    ax.set_xlim(-0.4, len(shots) + 1.0)
axs[0].set_ylim(59, 80.5)
axs[1].set_ylim(25, 50.5)
fig.legend(list(legend.values()), list(legend.keys()), loc="lower center", ncol=2, fontsize=12, frameon=False,
           bbox_to_anchor=(0.5, -0.24), handlelength=3)

for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
print(f"{out}.pdf, {out}.png")
