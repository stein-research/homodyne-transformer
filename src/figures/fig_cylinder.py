"""Figure: where the TD-Born Transformer's products are read on the time-domain lattice.

(a) The light leaves the source as one long string of 10 ns time bins. A short delay links each bin to the next and a
long delay links it to the bin N later, so wound N bins to a turn the string is a 2D lattice rolled into a cylinder
that grows along time. A product Re(a conj b) is one linked pair read at two angles, arg a and -arg b: highlighted
pairs, their ends coloured by angle. (b) One such pair: the mean product of the two outcomes is -c cos(arg a - arg b);
the computer multiplies the magnitudes back, sums over the channels, squares and divides by the row sum.

Drawn from the model's definition (native_model.py, step6_links.py) and the lattice of arXiv 2506.16147, not from a run
and not from any published drawing. N is drawn as 16 (101 in step 10); each dot stands for a macronode.

    python fig_cylinder.py [--out figures/cylinder]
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
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figures/cylinder"
INK, MUTED, LINE, ACCENT = "#2b2f36", "#495057", "#9aa3ad", "#d9480f"
HUE = matplotlib.colormaps["twilight_shifted"]        # cyclic: an angle and the same angle + 2 pi share a colour

N, TURNS, R, PITCH = 16, 14, 1.55, 0.8               # bins per turn, turns drawn, radius, axial step per turn
AZ, EL = 0.38, 0.42                                            # view elevation (radians)
rng = np.random.default_rng(4)


def place(k):
    """3D point of bin k on the helix, then the screen point and its depth (> 0 is the near side)."""
    phi = 2 * math.pi * k / N
    X, Y, Z = PITCH * k / N, R * math.cos(phi), R * math.sin(phi)
    X -= PITCH * TURNS / 2
    x1, y1 = X * math.cos(AZ) - Y * math.sin(AZ), X * math.sin(AZ) + Y * math.cos(AZ)   # turn about the vertical
    return x1, Z * math.cos(EL) - y1 * math.sin(EL), y1 * math.cos(EL) + Z * math.sin(EL)


K = N * TURNS
pts = np.array([place(k)[:2] for k in range(K)])
depth = np.array([place(k)[2] for k in range(K)])
near = depth > 0

fig = plt.figure(figsize=(11.0, 4.6))
ax = fig.add_axes([0.0, 0.0, 0.70, 1.0])
ax.axis("off")
ax.set_aspect("equal")


def link(i, j, **kw):
    front = near[i] and near[j]
    ax.plot(*pts[[i, j]].T, color=kw.pop("color", LINE), lw=kw.pop("lw", 0.7 if front else 0.45),
            alpha=kw.pop("alpha", 0.95 if front else 0.4), zorder=kw.pop("zorder", 2 if front else 1),
            solid_capstyle="round", **kw)


for k in range(K):                                    # short delay: k to k+1; long delay: k to k+N
    if k + 1 < K:
        link(k, k + 1)
    if k + N < K:
        link(k, k + N, color="#b98a3e")
ax.scatter(*pts[~near].T, s=5, color="#c3c8ce", zorder=1, lw=0)
ax.scatter(*pts[near].T, s=9, color="#8d95a0", zorder=3, lw=0)

# products being read: consecutive short links on the near side, a stretch of the run
read = [k for k in range(5 * N, 9 * N, 1) if k % 2 == 0 and near[k] and near[k + 1] and depth[k] > 0.5 * R]
for k in read:
    a, b = rng.uniform(0, 2 * math.pi, 2)
    link(k, k + 1, color=ACCENT, lw=2.4, alpha=1, zorder=5)
    ax.scatter(*pts[k], s=46, color=HUE(a / (2 * math.pi)), edgecolor=INK, lw=0.6, zorder=6)
    ax.scatter(*pts[k + 1], s=46, color=HUE(b / (2 * math.pi)), edgecolor=INK, lw=0.6, zorder=6)
pick = read[len(read) // 2]
ax.annotate("one product $\\mathrm{Re}(a\\,\\bar b)$:\na linked pair read at\n$\\arg a$ and $-\\arg b$",
            pts[pick] * 0.5 + pts[pick + 1] * 0.5, xytext=(pts[pick][0] - 2.6, 3.0), fontsize=10.5, color=INK, ha="center",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkB=1), zorder=7)

# where the short and long delays are, near the end of the cylinder
k0 = max(range(K - 2 * N, K - 1), key=lambda k: depth[k])
x0, x1 = pts[:, 0].min(), pts[:, 0].max()


def axis_point(X, drop):
    """Screen point on the line under the tube at axial position X, drop units below its lowest point."""
    c = math.cos(AZ) * (X - PITCH * TURNS / 2), math.sin(AZ) * (X - PITCH * TURNS / 2)
    return np.array([c[0], -c[1] * math.sin(EL) - R * math.cos(EL) - drop])


ta, tb = axis_point(-0.3, 1.0), axis_point(PITCH * TURNS + 0.6, 1.0)
ax.add_patch(FancyArrowPatch(ta, tb, arrowstyle="-|>", mutation_scale=13, color=INK, lw=1.1))
ang = math.degrees(math.atan2(tb[1] - ta[1], tb[0] - ta[0]))
ax.text(*(ta + [0.1, -0.15]), "time: one string of 10 ns bins of light, wound $N$ bins to a turn", fontsize=10.5,
        color=INK, ha="left", va="top", rotation=ang, rotation_mode="anchor")
ax.annotate("short delay: the next bin\n(10 ns later,\nabout 2 m of fibre)", pts[k0] * 0.5 + pts[k0 + 1] * 0.5,
            xytext=(x1 + 0.2, pts[k0][1] + 1.3), fontsize=10, color=MUTED, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=2))
ax.annotate("long delay: $N$ bins later\n(about 200 m of fibre)", pts[k0 - N] * 0.5 + pts[k0] * 0.5,
            xytext=(x1 + 0.2, pts[k0][1] - 0.2), fontsize=10, color="#8a6428", ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color="#b98a3e", lw=0.7, shrinkB=2))
ax.text(x0 - 0.1, pts[:, 1].max() + 1.3, "(a)", fontsize=14, weight="bold", color=INK)
ax.set_xlim(x0 - 0.3, x1 + 4.2), ax.set_ylim(tb[1] - 1.2, pts[:, 1].max() + 1.6)

# colour key for the angles
cax = fig.add_axes([0.50, 0.86, 0.09, 0.03])
cax.imshow(np.linspace(0, 1, 256)[None], cmap=HUE, aspect="auto", extent=(0, 2 * math.pi, 0, 1))
cax.set_yticks([]), cax.set_xticks([0, math.pi, 2 * math.pi], ["0", "$\\pi$", "$2\\pi$"])
cax.tick_params(labelsize=9, length=2, colors=MUTED)
for s in cax.spines.values():
    s.set_visible(False)
cax.set_title("detector angle", fontsize=9.5, color=MUTED, pad=3)

# (b): one link, read
bx = fig.add_axes([0.71, 0.0, 0.33, 1.0])
bx.axis("off")
bx.set_xlim(0, 10), bx.set_ylim(-0.6, 12.3)
bx.text(0.2, 11.55, "(b)", fontsize=14, weight="bold", color=INK)
bx.text(1.3, 11.6, "one linked pair, many readings", fontsize=11.5, color=INK, va="center")
qa, kb = 0.9, 2.6                                     # the two angles drawn
for cx, ang, lab in ((2.3, qa, "$\\arg a$"), (7.7, -kb, "$-\\arg b$")):
    bx.scatter(cx, 9.6, s=420, color=HUE((ang % (2 * math.pi)) / (2 * math.pi)), edgecolor=INK, lw=0.9, zorder=4)
    bx.plot([cx, cx + 0.75 * math.cos(ang)], [9.6, 9.6 + 0.75 * math.sin(ang)], color=INK, lw=1.4, zorder=5)
    bx.add_patch(Arc((cx, 8.35), 0.6, 0.6, theta1=0, theta2=180, color=ACCENT, lw=1.3))
    bx.plot([cx - 0.3, cx + 0.3], [8.35, 8.35], color=ACCENT, lw=1.3)
    bx.text(cx, 7.75, ("$m$" if cx < 5 else "$m'$") + f" at {lab}", fontsize=10, color=INK, ha="center", va="top")
bx.plot([2.3, 7.7], [9.6, 9.6], color=ACCENT, lw=3, zorder=2)
bx.text(5.0, 9.85, "entangled link", fontsize=10, color=ACCENT, ha="center")
bx.text(5.0, 8.35, "homodyne\ndetectors", fontsize=9, color=MUTED, ha="center", va="center")

steps = [("light", "$\\langle m\\,m'\\rangle = -c\\,\\cos(\\arg a - \\arg b)$", "#fbe3c4"),
         ("computer", "$\\times\\,(-|a|\\,|b|/c)$, summed $\\to\\ \\mathrm{Re}\\langle q|k\\rangle$", "#e9ecef"),
         ("computer", "squared, over the row sum $\\to$ attention", "#e9ecef")]
y = 5.9
for who, txt, col in steps:
    bx.add_patch(FancyBboxPatch((0.35, y - 0.6), 9.3, 1.25, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=col, ec="none"))
    bx.text(0.6, y + 0.4, who, fontsize=9, color=MUTED, va="center", style="italic")
    bx.text(5.0, y - 0.15, txt, fontsize=9.5, color=INK, va="center", ha="center")
    if y < 5.9:
        bx.add_patch(FancyArrowPatch((5.0, y + 1.15), (5.0, y + 0.7), arrowstyle="-|>", mutation_scale=10,
                                     color=INK, lw=0.9))
    y -= 1.75
bx.add_patch(FancyArrowPatch((5.0, 6.75), (5.0, 6.5), arrowstyle="-|>", mutation_scale=10, color=INK, lw=0.9))
bx.text(5.0, 0.55, "The same pairs read the MLP's products.\nLight gives only the cosine; magnitudes,\nsquares and sums are on the computer.",
        fontsize=8.5, color=MUTED, ha="center", va="center")

import matplotlib.text as mtext
for t in fig.findobj(mtext.Text):                     # print size: the figure is set at about half its width
    t.set_fontsize(t.get_fontsize() * 1.3)
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight", pad_inches=0.08)
print(f"{out}.pdf, {out}.png")
