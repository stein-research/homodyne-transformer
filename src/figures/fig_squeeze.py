"""Figure: two ways to a softmax readout. (a) Writing Why's n passes, (1 + x/n)^{2n}, which approach e^{2x} only as n
grows. (b) Time-domain light: one squeezing gate (one macronode, angles -t, t) stretches a quadrature by cot t, so the
measured variance is e^{2r} at once; each word gets its own r, set by its score. (c) How close each comes to softmax
on Writing Why's softmax-limit model (results/step9_euler.json): passes against the squeeze's cap, with angle errors.

    python fig_squeeze.py [--out figures/squeeze]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import glob
import json
import math
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#495057", "axes.labelcolor": "#2b2f36",
                     "xtick.color": "#495057", "ytick.color": "#495057"})
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figures/squeeze"
INK, MUTED, LINE, ACCENT, BLUE = "#2b2f36", "#495057", "#c9ced6", "#d9480f", "#1c7ed6"
rows = json.load(open("results/step9_euler.json"))["rows"]

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})
fig = plt.figure(figsize=(10.5, 9.0))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], wspace=0.28, hspace=0.42, left=0.08, right=0.98, top=0.92, bottom=0.07)

# (a) n passes
a = fig.add_subplot(gs[0, 0])
x = np.linspace(-3, 0.6, 400)
for n, c in zip((1, 2, 4, 16), ("#ced4da", "#adb5bd", "#868e96", "#495057")):
    a.plot(x, np.clip(1 + x / n, 0, None) ** (2 * n), color=c, lw=1.6, label=f"n = {n}")
a.plot(x, np.exp(2 * x), color=ACCENT, lw=2.2, ls="--", label=r"$e^{2x}$ (softmax)")
a.set_yscale("log"), a.set_ylim(1e-3, 5), a.set_xlim(-3, 0.6)
a.set_xlabel(r"word's score $x$"), a.set_ylabel("weight before normalising")
a.legend(frameon=False, fontsize=12, loc="lower right")
a.set_title("(a) n passes: light through a mask n times\n" + r"weight $(1 + x/n)^{2n}$, softmax only as $n\to\infty$",
            fontsize=13.5, color=INK, loc="left")

# (b) one squeeze
b = fig.add_subplot(gs[0, 1])
b.set_xlim(0, 10), b.set_ylim(-0.7, 6.2), b.axis("off")
b.set_title("(b) Time-domain light: one squeezing gate per word\n" + r"variance $\cot^2\theta = e^{2r}$ at once, $r$ from the score",
            fontsize=13.5, color=INK, loc="left")
words = [("dog", 1.15), ("park", 0.7), ("the", 0.0)]
for i, (w, r) in enumerate(words):
    y = 5.0 - 1.75 * i
    b.add_patch(Ellipse((0.9, y), 0.62, 0.62, fc="#e9ecef", ec=MUTED, lw=1))
    b.text(0.9, y - 0.62, "vacuum", ha="center", fontsize=11, color=MUTED)
    b.add_patch(FancyArrowPatch((1.35, y), (2.35, y), arrowstyle="-|>,head_length=4,head_width=2.4", color=INK, lw=1))
    t = math.atan(math.exp(-r))
    b.text(1.85, y + 0.28, rf"$\theta$ = {math.degrees(t):.1f}°", ha="center", fontsize=12, color=ACCENT)
    s = math.exp(r)
    b.add_patch(Ellipse((3.7, y), 0.62 / s, 0.62 * s, fc="#fbe3c4", ec=ACCENT, lw=1.2))
    b.text(2.95, y + 0.62, f'"{w}"', ha="right", fontsize=13, color=INK, style="italic")
    b.add_patch(FancyArrowPatch((4.35, y), (5.25, y), arrowstyle="-|>,head_length=4,head_width=2.4", color=INK, lw=1))
    b.text(4.8, y + 0.22, "homodyne", ha="center", fontsize=11, color=MUTED)
    v = math.exp(2 * r)
    b.add_patch(plt.Rectangle((5.5, y - 0.22), 0.36 * v, 0.44, fc=ACCENT, alpha=0.85, ec="none"))
    b.text(5.6 + 0.36 * v, y, f"{v:.1f}", va="center", fontsize=12, color=INK)
b.text(5.5, 5.85, r"measured variance $\propto e^{2r}$", fontsize=12, color=MUTED)
tot = sum(math.exp(2 * r) for _, r in words)
b.text(4.6, -0.25, r"$P(\mathrm{word}) = e^{2r}\,/\,\sum e^{2r}$" + f"\n= {', '.join(f'{math.exp(2 * r) / tot:.2f}' for _, r in words)}",
       fontsize=12, color=INK, va="center")
b.text(0.0, -0.25, "one macronode,\nangles (−θ, θ, −θ, θ)", fontsize=11, color=MUTED, va="center")

# (c) n passes, (d) one squeeze per word: two sweeps, two panels, one y axis
c = fig.add_subplot(gs[1, 0])
ns = [1, 2, 4, 8, 16, 64]
c.plot(ns, [rows[f"n-pass {n}"]["tv_to_softmax"] for n in ns], "o-", color=MUTED, lw=1.6, ms=5)
c.set_xscale("log", base=2), c.set_xticks(ns, [str(n) for n in ns])
c.set_xlabel(r"passes $n$"), c.set_ylabel("distance to softmax (total variation)")
c.set_ylim(0, 1)
c.set_title("(c) distance to softmax: $n$ passes", fontsize=13.5, color=INK, loc="left")
d = fig.add_subplot(gs[1, 1], sharey=c)
dbs = [10, 20, 30, 40]
d.plot(dbs, [rows[f"squeeze cap {D} dB"]["tv_to_softmax"] for D in dbs], "s-", color=ACCENT, lw=2, ms=5, label="exact angles")
for sg, ls in ((3, "--"), (10, ":")):
    d.plot(dbs, [rows[f"squeeze {D} dB, angle error {sg} mrad"]["tv_to_softmax"] for D in dbs], "s" + ls, color=ACCENT,
           lw=1.4, ms=4, alpha=0.75, label=f"angles off {sg} mrad")
d.set_xlim(7, 43), d.set_xticks(dbs), d.set_xlabel("squeeze cap (dB)")
d.tick_params(labelleft=True)
d.legend(frameon=False, fontsize=12, loc="center right")
d.set_title("(d) distance to softmax: one squeeze per word", fontsize=13.5, color=INK, loc="left")
for e in ("png", "pdf"):
    fig.savefig(f"{out}.{e}", dpi=200)
print(f"wrote {out}.png / .pdf")
