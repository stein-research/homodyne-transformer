"""Figure: what the detector angle is. (a) One mode of light in phase space (x, p): a homodyne detector at angle theta
reads m = x cos theta + p sin theta, the shadow of the state on the line at theta; a squeezed state casts a narrow
shadow at one angle and a wide one at another. (b) How the angle is set: the phase of the strong local oscillator
against the signal, one turn per wavelength. (c) Two halves of an entangled link read at two angles: the outcomes are
anti-correlated, uncorrelated or correlated as the difference of the angles turns, <m m'> = -c cos(difference).

Drawn from the machine model (step4_const.py: 5 dB squeezed, 10 dB anti-squeezed resource; step6_links.py law), not
from a run. Each scatter is 400 draws of that law.

    python fig_phase_space.py [--out figures/phase_space]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import glob
import math
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Arc, Polygon

from step4_const import A_RES, S_RES

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figures/phase_space"
INK, MUTED, LINE, ACCENT, BLUE = "#2b2f36", "#495057", "#c9ced6", "#d9480f", "#1c7ed6"
rng = np.random.default_rng(1)

fig = plt.figure(figsize=(12.4, 5.2))

# (a) one squeezed mode, read at two angles
ax = fig.add_axes([0.0, 0.05, 0.33, 0.85])
ax.set_aspect("equal"), ax.axis("off")
L = 3.6
ax.set_xlim(-L - 0.3, L + 0.3), ax.set_ylim(-L - 0.3, L + 0.3), ax.set_aspect("equal")
for d in ((1, 0), (0, 1)):
    ax.add_patch(FancyArrowPatch((-L * d[0], -L * d[1]), (L * d[0], L * d[1]), arrowstyle="-|>", mutation_scale=11,
                                 color=MUTED, lw=0.9))
ax.text(L, -0.3, "$x$", fontsize=13, color=MUTED, ha="right", va="top")
ax.text(0.15, L, "$p$", fontsize=13, color=MUTED, ha="left", va="top")
sx, sp = math.sqrt(2 * S_RES), math.sqrt(2 * A_RES) * 0.40             # drawn one-sd half-axes (p shrunk to fit)
for k, a in ((1.0, 0.35), (1.6, 0.14)):
    ax.add_patch(Ellipse((0, 0), 2 * k * sx, 2 * k * sp, fc=BLUE, ec="none", alpha=a))
ax.add_patch(Ellipse((0, 0), 2 * 0.71, 2 * 0.71, fc="none", ec=MUTED, lw=0.8, ls=(0, (3, 2))))
ax.text(0.62, -0.78, "vacuum", fontsize=8.5, color=MUTED)


def shadow(th, col, lab, side, off=2.5, span=3.4):
    """The line at angle th and the distribution of m on it (the state's shadow), drawn beside the line."""
    u, n = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    ax.plot(*np.c_[-L * u, L * u], color=col, lw=1.4)
    sd = math.sqrt((sx * math.cos(th)) ** 2 + (sp * math.sin(th)) ** 2)
    t = np.linspace(-span, span, 400)
    h = 1.0 * np.exp(-t ** 2 / (2 * sd ** 2))                              # same peak: the width is what differs
    off = off * side
    curve = t[:, None] * u + (off + side * h)[:, None] * n
    ax.plot(*curve.T, color=col, lw=1.6)
    ax.add_patch(Polygon(np.r_[curve, (t[:, None] * u + off * n)[::-1]], fc=col, ec="none", alpha=0.15))
    base = t[:, None] * u + off * n
    ax.plot(*base.T, color=col, lw=0.6, alpha=0.6)
    ax.text(*(L * u * 0.98 + 0.3 * n), lab, color=col, fontsize=11, ha="center", va="center")


shadow(0.0, ACCENT, r"$\alpha=0$", -1)
shadow(math.radians(62), INK, r"$\alpha$", 1, off=2.0, span=3.2)
ax.add_patch(Arc((0, 0), 1.9, 1.9, theta1=0, theta2=62, color=INK, lw=1))
ax.text(1.05, 0.62, r"$\alpha$", fontsize=11, color=INK)
fig.text(0.005, 0.99, "(a)", fontsize=14, weight="bold", color=INK, va="top")
fig.text(0.045, 0.985, "one mode of light in phase space", fontsize=11, color=INK, va="top")
ax.text(0, -L - 0.45, r"a detector at angle $\alpha$ reads $m = x\cos\alpha + p\sin\alpha$:" "\n"
        "the shadow of the light on that line (curves, same height):\n" r"narrow at $\alpha=0$, wide at the other angle", fontsize=10, color=MUTED, ha="center", va="top")

# (b) how the angle is set
bx = fig.add_axes([0.34, 0.05, 0.30, 0.85])
bx.axis("off"), bx.set_xlim(0, 10), bx.set_ylim(-1.2, 10)
fig.text(0.335, 0.99, "(b)", fontsize=14, weight="bold", color=INK, va="top")
fig.text(0.375, 0.985, "how the angle is set: homodyne detection", fontsize=11, color=INK, va="top")
bx.add_patch(FancyArrowPatch((0.4, 5.6), (4.25, 5.6), arrowstyle="-|>", mutation_scale=12, color=BLUE, lw=2.2))
bx.text(0.4, 6.4, "signal: one 10 ns bin\nfrom the lattice", fontsize=9.5, color=BLUE, va="bottom")
bx.add_patch(FancyArrowPatch((4.6, 1.3), (4.6, 5.25), arrowstyle="-|>", mutation_scale=12, color=ACCENT, lw=3.2))
bx.add_patch(FancyBboxPatch((4.05, 2.4), 1.1, 0.9, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fff4e6",
                            ec=ACCENT, lw=1.2, zorder=4))
bx.text(4.6, 2.85, r"$\alpha$", fontsize=13, color=ACCENT, ha="center", va="center", zorder=5)
bx.text(5.35, 2.85, "phase shifter,\nset by the FPGA\nfor each bin", fontsize=9, color=ACCENT, va="center")
bx.text(4.6, 1.05, "strong reference laser (local oscillator)", fontsize=9.5, color=ACCENT, ha="center", va="top")
bx.plot([4.15, 5.05], [5.15, 6.05], color=INK, lw=2.4)                        # 50:50 beam splitter
bx.text(5.25, 4.95, "50:50 beam\nsplitter", fontsize=9, color=MUTED, ha="left", va="top")
for (x0, y0), (x1, y1) in (((4.95, 5.6), (7.0, 5.6)), ((4.6, 5.95), (4.6, 7.9))):
    bx.plot([x0, x1], [y0, y1], color="#845ef7", lw=2)
for cx, cy, rot in ((7.25, 5.6, -90), (4.6, 8.15, 0)):
    bx.add_patch(Arc((cx, cy), 0.55, 0.55, theta1=rot - 90 + 180, theta2=rot + 90 + 180, color=INK, lw=1.6))
bx.text(7.75, 5.45, "photodiode", fontsize=8.5, color=MUTED, ha="left", va="top")
bx.text(4.2, 8.15, "photodiode", fontsize=8.5, color=MUTED, ha="right", va="center")
bx.add_patch(FancyBboxPatch((7.6, 7.45), 1.9, 1.1, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#e9ecef",
                            ec="none"))
bx.text(8.55, 8.0, "subtract\n$\\to m$", fontsize=10, color=INK, ha="center", va="center")
bx.plot([7.5, 7.5, 7.6], [5.6, 8.0, 8.0], color=MUTED, lw=0.8), bx.plot([4.9, 7.6], [8.15, 8.15], color=MUTED,
                                                                         lw=0.8)
bx.text(4.6, -1.1, r"turning $\alpha$ by $2\pi$ shifts the reference" "\n"
        r"by one wavelength: 1545 nm, about 5 fs of light", fontsize=10, color=MUTED, ha="center", va="bottom")

# (c) an entangled pair read at two angles
v, c = (A_RES + S_RES) / 2, (A_RES - S_RES) / 2
cx = fig.add_axes([0.715, 0.12, 0.27, 0.38])
d = np.linspace(-math.pi, math.pi, 200)
cx.plot(d, -c * np.cos(d) / v, color=INK, lw=1.6)
cx.axhline(0, color=LINE, lw=0.8)
cx.set_xticks([-math.pi, -math.pi / 2, 0, math.pi / 2, math.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
cx.set_xlabel(r"difference of the two angles, $\arg a - \arg b$", fontsize=10, color=INK)
cx.set_ylabel("$\\langle m\\,m'\\rangle / v$", fontsize=10, color=INK, labelpad=2)
cx.tick_params(labelsize=9, colors=MUTED)
for s in ("top", "right"):
    cx.spines[s].set_visible(False)
cx.text(0, 1.33, r"$\langle m\,m'\rangle / v = -(c/v)\,\cos(\arg a - \arg b)$", fontsize=10, color=INK,
        ha="center", va="top")
cx.set_ylim(-1.15, 1.4)
fig.text(0.665, 0.99, "(c)", fontsize=14, weight="bold", color=INK, va="top")
fig.text(0.705, 0.985, "two halves of an entangled link, read at two angles", fontsize=11, color=INK, va="top")
for i, (dd, lab) in enumerate(((0.0, "$\\Delta=0$:\nanti-correlated"), (math.pi / 2, "$\\Delta=\\pi/2$:\nunrelated"),
                               (math.pi, "$\\Delta=\\pi$:\ncorrelated"))):
    sa = fig.add_axes([0.72 + i * 0.095, 0.62, 0.075, 0.21])
    cov = np.array([[v, -c * math.cos(dd)], [-c * math.cos(dd), v]])
    m = rng.multivariate_normal([0, 0], cov, 400)
    sa.scatter(*m.T, s=3, color=ACCENT, alpha=0.5, lw=0)
    sa.set_xlim(-8, 8), sa.set_ylim(-8, 8), sa.set_aspect("equal")
    sa.set_xticks([]), sa.set_yticks([])
    for s in sa.spines.values():
        s.set_color(LINE)
    sa.set_title(lab, fontsize=9.5, color=INK, pad=3)
    sa.set_xlabel("$m$", fontsize=9, color=MUTED, labelpad=1), sa.set_ylabel("$m'$", fontsize=9, color=MUTED,
                                                                              labelpad=1)
    cx.plot([dd], [-c * math.cos(dd) / v], "o", color=ACCENT, ms=5, zorder=5)

import matplotlib.text as mtext
for t in fig.findobj(mtext.Text):                     # print size: the figure is set at about half its width
    t.set_fontsize(t.get_fontsize() * 1.3)
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight", pad_inches=0.08)
print(f"{out}.pdf, {out}.png")
