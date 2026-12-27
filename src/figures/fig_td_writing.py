"""Figure: the TD-Born Transformer for writing (TinyStories), the transformer only. Same style as fig_native_arch.py;
the light behind each meter is drawn there (Fig. 3). Drawn from the model's definition (td_lm.py: causal attention
with the reference key, Writing Why's MLP and 16-pass readout over 8,192 words), not from a trained run.

    python fig_td_writing.py [--out figures/td_writing]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import glob
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})

out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figures/td_writing"
INK, MUTED, ACCENT = "#2b2f36", "#495057", "#d9480f"
FILL = dict(emb="#f9dcdf", att="#fbe3c4", mlp="#cfe8f4", read="#dcdcf2", out="#d6ecd2")

U = 0.4933
XM, Y0, Y1 = 14.6, -0.9, 20.45
fig = plt.figure(figsize=(XM * U, (Y1 - Y0) * U))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, XM), ax.set_ylim(Y0, Y1)
ax.axis("off")
X, W, WI = 7.1, 6.3, 5.9
TF, SF = 15, 11.6                                                    # box titles, box text (pt)
LH = 0.43                                                            # one line of box text (units)


def hgt(lines):
    return 0.95 + LH * lines


def meter(cx, cy, r=0.27, lw=1.6):
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=0, theta2=180, color=ACCENT, lw=lw, zorder=6))
    ax.plot([cx - r, cx + r], [cy, cy], color=ACCENT, lw=lw, solid_capstyle="round", zorder=6)
    ax.plot([cx, cx + 0.62 * r], [cy, cy + 0.78 * r], color=ACCENT, lw=lw * 0.9, solid_capstyle="round", zorder=6)


def box(y0, title, sub, kind, meas=False, x=X, w=W, fs=TF):
    """Box from y0 upwards; returns its top."""
    n = sub.count("\n") + 1 if sub else 0
    h = hgt(n) if sub else 1.0
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.07, y0 - 0.08), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="#000000", alpha=0.06, ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((x - w / 2, y0), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=FILL[kind], ec=INK, lw=1.3, zorder=4))
    ty = y0 + h - 0.45 if sub else y0 + h / 2
    ax.text(x, ty, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=5)
    if sub:
        ax.text(x, ty - 0.36, sub, ha="center", va="top", fontsize=SF, color=MUTED, linespacing=1.3, zorder=5)
    if meas:
        meter(x + w / 2 - 0.5, y0 + h - 0.42)
    return y0 + h


def arrow(x0, y0, x1, y1, color=INK, lw=1.3, z=5):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=z))


def node(x, y):
    ax.add_patch(plt.Circle((x, y), 0.25, fc="white", ec=INK, lw=1.2, zorder=6))
    for dx, dy in ((0.13, 0), (0, 0.13)):
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=INK, lw=1.2, zorder=7)


G = 0.45                                                             # gap for an arrow
ax.text(X, 0.35, "Once upon a time …", ha="center", va="center", fontsize=14, style="italic", color=INK)
arrow(X, 0.65, X, 1.1)
top = box(1.1, "Word embedding", "32 complex numbers per word", "emb")
yn = top + G + 0.25
arrow(X, top, X, yn - 0.25)
node(X, yn)
box(yn - 0.5, "Position vector", None, "emb", x=1.95, w=3.3, fs=13.5)
arrow(3.6, yn, X - 0.25, yn)
arrow(X, yn + 0.25, X, yn + 0.25 + G)
top = box(yn + 0.25 + G, "Phase and amplitude", r"$\times\, e^{i\omega_k t}$,   $\times\, a_t$ per word", "emb")
by0 = top + 0.4
ya = by0 + 0.75
arrow(X, top, X, ya)
rx = X - WI / 2 - 0.45
ta = box(ya, "Born attention", r"causal, $j\leq i$: Re$\,\langle q_i|k_j\rangle$, squared," + "\nover its row sum\nand the reference key",
         "att", meas=True, w=WI)
c1 = ta + G + 0.25
arrow(X, ta, X, c1 - 0.25)
node(X, c1)
ax.plot([X, rx, rx], [ya - 0.35, ya - 0.35, c1], color=MUTED, lw=1.2, zorder=4)
arrow(rx, c1, X - 0.25, c1, color=MUTED, lw=1.2)
ym = c1 + 0.25 + G + 0.2
arrow(X, c1 + 0.25, X, ym)
tm = box(ym, "Bilinear MLP", "four products Re$\\,[(W_1h)\\,(W_2h)^{*}]$,\nthen $W_3$", "mlp", meas=True, w=WI)
c2 = tm + G + 0.25
arrow(X, tm, X, c2 - 0.25)
node(X, c2)
ax.plot([X, rx, rx], [ym - 0.33, ym - 0.33, c2], color=MUTED, lw=1.2, zorder=4)
arrow(rx, c2, X - 0.25, c2, color=MUTED, lw=1.2)
by1 = c2 + 0.75
bx0, bx1 = X - WI / 2 - 0.85, X + WI / 2 + 0.45
ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.4",
                            fc="#f2f2f2", ec=INK, lw=1.4, zorder=2))
ax.text(bx0 - 0.55, (by0 + by1) / 2, "×2", ha="center", va="center", fontsize=20, fontweight="bold", color=INK)
ax.text(bx1 - 0.2, by1 - 0.35, "block", ha="right", va="center", fontsize=12, color=MUTED, style="italic", zorder=5)
yr = by1 + 0.55
arrow(X, c2 + 0.25, X, yr)
tr = box(yr, "$n$-pass readout", "as before, $n=16$ passes\nover 8,192 words,\non the computer", "read")
yo = tr + G
arrow(X, tr, X, yo)
to = box(yo, "Next-word probabilities", "8,192 words", "out")
ymid = yo + hgt(1) / 2
ax.text(X, to + 1.45, "The TD-Born Transformer", ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
ax.text(X, to + 0.7, "writing: TinyStories; products read from light,\neverything else on the computer", ha="center",
        va="center", fontsize=12.5, color=MUTED, style="italic", linespacing=1.3)
ex = X + W / 2 + 0.8
ax.plot([X + W / 2 + 0.05, ex, ex], [ymid, ymid, 0.35], color=ACCENT, lw=1.4, ls=(0, (4, 2.5)), zorder=3)
arrow(ex, 0.35, X + 2.35, 0.35, color=ACCENT, lw=1.4)
ax.text(ex + 0.4, (by0 + by1) / 2, "sample, append, repeat", rotation=90, ha="center", va="center", fontsize=13,
        fontweight="bold", color=ACCENT)
meter(0.75, -0.5)
ax.text(1.25, -0.48, "read from light as in Fig. 3 (simulated); the rest on the computer", ha="left", va="center",
        fontsize=11.5, color=MUTED)
fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
print("wrote", out + ".png / .pdf")
