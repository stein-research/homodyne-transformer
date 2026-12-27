"""Figure: the architecture of the TD-Born Transformer (NativeBorn in the code) (left, bottom to top) and the one operation of light behind its attention, MLP and
readout (right): the correlation of two homodyne outcomes on an entangled link of the time-domain lattice. Style of
fig_arch.py. Drawn from the model's definition (native_model.py, link readout), not from a trained run; the scatter is
sampled from the law of step6_links.py for a 5 dB / 10 dB resource.

    python fig_native_arch.py [--out figures/native_arch]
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
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "figures/native_arch"
S = float(sys.argv[sys.argv.index("--machine-scale") + 1]) if "--machine-scale" in sys.argv else 1.0   # poster: a larger machine
INK, MUTED, LINE, ACCENT = "#2b2f36", "#495057", "#c9ced6", "#d9480f"
FILL = dict(emb="#f9dcdf", att="#fbe3c4", mlp="#cfe8f4", read="#dcdcf2", out="#d6ecd2", comb="#f3f5c6")

U = 0.4933                                                           # inches per unit, as Reading Why's figure
XM, YM = 25.4, 17.2
Y1 = 23.0                                                            # generous; the saved figure is cropped
fig = plt.figure(figsize=(XM * U, Y1 * U))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, XM), ax.set_ylim(0, Y1)
ax.axis("off")
X, W = 5.0, 4.6


def meter(cx, cy, r=0.2, lw=1.3):
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=0, theta2=180, color=ACCENT, lw=lw, zorder=6))
    ax.plot([cx - r, cx + r], [cy, cy], color=ACCENT, lw=lw, solid_capstyle="round", zorder=6)
    ax.plot([cx, cx + 0.62 * r], [cy, cy + 0.78 * r], color=ACCENT, lw=lw * 0.9, solid_capstyle="round", zorder=6)


def box(y, h, title, sub, kind, meas=False, x=X, w=W, fs=13.75):
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.06, y - h / 2 - 0.07), w, h, boxstyle="round,pad=0,rounding_size=0.22",
                                fc="#000000", alpha=0.06, ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.22",
                                fc=FILL[kind], ec=INK, lw=1.1, zorder=4))
    ty = y + (0.17 * (sub.count("\n") + 1) if sub else 0)
    ax.text(x, ty, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=5)
    if sub:
        ax.text(x, ty - 0.27, sub, ha="center", va="top", fontsize=10.75, color=MUTED, linespacing=1.35, zorder=5)
    if meas:
        meter(x + w / 2 - 0.42, y + h / 2 - 0.36)


def arrow(x0, y0, x1, y1, color=INK, lw=1.1, z=5):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=z))


def node(x, y, times=False):
    ax.add_patch(plt.Circle((x, y), 0.2, fc="white", ec=INK, lw=1.0, zorder=6))
    d = 0.1 / math.sqrt(2) if times else 0.1
    for dx, dy in (((d, d), (d, -d)) if times else ((d, 0), (0, d))):
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=INK, lw=1.0, zorder=7)


# ------------------------------------------------------------------------------------------------- the whole model
XL, WL, WIL = 4.85, 6.2, 5.8                                         # the model column: centre, box widths
TF, SF, LH = 15, 11.6, 0.43                                          # box titles, box text (pt); a line of box text


def lbox(y0, title, sub, kind, meas=False, x=XL, w=WL, fs=TF):
    """A model box from y0 upwards; returns its top."""
    n = sub.count("\n") + 1 if sub else 0
    h = 0.95 + LH * n if sub else 1.0
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.07, y0 - 0.08), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="#000000", alpha=0.06, ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((x - w / 2, y0), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=FILL[kind], ec=INK, lw=1.3, zorder=4))
    ty = y0 + h - 0.45 if sub else y0 + h / 2
    ax.text(x, ty, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=5)
    if sub:
        ax.text(x, ty - 0.36, sub, ha="center", va="top", fontsize=SF, color=MUTED, linespacing=1.3, zorder=5)
    if meas:
        meter(x + w / 2 - 0.5, y0 + h - 0.42, r=0.27, lw=1.6)
    return y0 + h


def larrow(x0, y0, x1, y1, color=INK, lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=5))


def lnode(x, y):
    ax.add_patch(plt.Circle((x, y), 0.25, fc="white", ec=INK, lw=1.2, zorder=6))
    for dx, dy in ((0.13, 0), (0, 0.13)):
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=INK, lw=1.2, zorder=7)


X = XL
G = 0.45
ax.text(X, 0.35, "premise  ⟨sep⟩  hypothesis", ha="center", va="center", fontsize=14, style="italic", color=INK)
larrow(X, 0.65, X, 1.1)
top = lbox(1.1, "Word embedding", "32 complex numbers per word", "emb")
yn = top + G + 0.25
larrow(X, top, X, yn - 0.25)
lnode(X, yn)
lbox(yn - 0.5, "Position", None, "emb", x=1.0, w=1.9, fs=13.5)
larrow(1.95, yn, X - 0.25, yn)
larrow(X, yn + 0.25, X, yn + 0.25 + G)
top = lbox(yn + 0.25 + G, "Phase and amplitude", r"$\times\, e^{i\omega_k t}$,   $\times\, a_t$ per word," + "\n+ reference slot", "emb")
by0 = top + 0.4
ya = by0 + 0.75
larrow(X, top, X, ya)
rx = X - WIL / 2 - 0.45
ta = lbox(ya, "Born attention", r"Re$\,\langle q_i|k_j\rangle$, squared," + "\nover its row sum", "att", meas=True, w=WIL)
y_att = ya + (ta - ya) / 2
c1 = ta + G + 0.25
larrow(X, ta, X, c1 - 0.25)
lnode(X, c1)
ax.plot([X, rx, rx], [ya - 0.35, ya - 0.35, c1], color=MUTED, lw=1.2, zorder=4)
larrow(rx, c1, X - 0.25, c1, color=MUTED, lw=1.2)
ym = c1 + 0.25 + G + 0.2
larrow(X, c1 + 0.25, X, ym)
tm = lbox(ym, "Bilinear MLP", r"Re$\,[(W_1h)\,(W_2h)^{*}]$," + "\nthen $W_3$", "mlp", meas=True, w=WIL)
y_mlp = ym + (tm - ym) / 2
c2 = tm + G + 0.25
larrow(X, tm, X, c2 - 0.25)
lnode(X, c2)
ax.plot([X, rx, rx], [ym - 0.33, ym - 0.33, c2], color=MUTED, lw=1.2, zorder=4)
larrow(rx, c2, X - 0.25, c2, color=MUTED, lw=1.2)
by1 = c2 + 0.75
bx0, bx1 = X - WIL / 2 - 0.85, X + WIL / 2 + 0.45
ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.4",
                            fc="#f2f2f2", ec=INK, lw=1.4, zorder=2))
ax.text(bx0 - 0.5, (by0 + by1) / 2, "×2", ha="center", va="center", fontsize=20, fontweight="bold", color=INK)
ax.text(bx1 - 0.2, by1 - 0.35, "block", ha="right", va="center", fontsize=12, color=MUTED, style="italic", zorder=5)
yc = by1 + 0.55
larrow(X, c2 + 0.25, X, yc)
tc = lbox(yc, "Coherent readout", "readout matrix,\n" + r"$\phi=\Sigma_t\,x_t$ over the words", "read")
yr = tc + G
larrow(X, tc, X, yr)
tr = lbox(yr, r"Born readout  $|\phi|^2$", r"$\Sigma_{t,u}\,$Re$(x_t\,x_u^{*})$, pairs of words", "read", meas=True)
y_read = yr + (tr - yr) / 2
yo = tr + G
larrow(X, tr, X, yo)
to = lbox(yo, r"$P_g$   Born probabilities", "entailment · neutral · contradiction", "out")
y_out = yo + (to - yo) / 2
ax.text(X, to + 1.45, "The TD-Born Transformer", ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
ax.text(X, to + 0.7, "reading: e-SNLI; products read from light,\neverything else on the computer", ha="center",
        va="center", fontsize=12.5, color=MUTED, style="italic", linespacing=1.3)
TOP = to + 1.9
ex = 8.6
ax.plot([X + WL / 2 + 0.05, ex, ex], [y_out, y_out, 0.35], color=ACCENT, lw=1.4, ls=(0, (4, 2.5)), zorder=3)
larrow(ex, 0.35, X + 2.75, 0.35, color=ACCENT, lw=1.4)
ax.text(ex + 0.4, (0.35 + y_att) / 2 - 0.4, "exact evidence per word", rotation=90, ha="center", va="center", fontsize=13,
        fontweight="bold", color=ACCENT)

# ------------------------------------------------------------------------------------------------- the machine
zx0, zx1, zy0, zy1 = 10.4, 25.1, 1.25, 16.05
# The machine is drawn in its own axes, centred on the model column; S > 1 (poster) enlarges it about its left edge
# PX. A machine point (xm, ym) lands at (PX + S (xm - PX), TOP/2 + S (ym - 8.3)) of the model's axes.
PX, MC = 10.2, 8.3
XMn = XM if S == 1 else PX + S * (25.35 - PX)
mx = lambda xm: PX + S * (xm - PX)
my = lambda ym: TOP / 2 + S * (ym - MC)
ROWS = dict(read=8.85, mlp=8.37, att=7.89)                           # their lines in "read from light"
ax_model = ax
ax_model.set_xlim(0, XMn)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(PX - PX / S, PX + (XMn - PX) / S), ax.set_ylim(MC - TOP / 2 / S, MC + (Y1 - TOP / 2) / S)
ax.axis("off")
ax.patch.set_alpha(0)
for y, kind, cx in ((y_read, "read", 9.9), (y_mlp, "mlp", 9.55), (y_att, "att", 9.2)):   # each box to its own row
    w_ = WL if kind == "read" else WIL
    ax_model.plot([X + w_ / 2 + 0.05, mx(cx), mx(cx)], [y, y, my(ROWS[kind])], color=ACCENT, lw=1.4, zorder=3)
    larrow(cx, ROWS[kind], 10.95, ROWS[kind], color=ACCENT, lw=1.4)
    ax.patches[-1].set_zorder(8)
ax.add_patch(FancyBboxPatch((zx0, zy0), zx1 - zx0, zy1 - zy0, boxstyle="round,pad=0,rounding_size=0.35", fc="#fffaf2",
                            ec=INK, lw=1.2, zorder=3))
ax.text(zx0 + 0.35, zy1 - 0.45, "The time-domain machine", fontsize=15.0, fontweight="bold", color=INK, va="center", zorder=5)
ax.text(zx1 - 0.35, zy1 - 0.45, "schematic; every reading simulated here", fontsize=11.0, color=MUTED, va="center",
        ha="right", style="italic", zorder=5)
LIGHT = "#ffe8a3"


def beam(xy, lw=7):
    xy = np.asarray(xy, float)
    ax.plot(*xy.T, color=LIGHT, lw=lw, solid_capstyle="butt", solid_joinstyle="round", zorder=3.6)
    ax.plot(*xy.T, color="#c99a2e", lw=0.8, zorder=3.7)


def splitter(x, y, s=0.34):
    ax.add_patch(plt.Rectangle((x - s / 2, y - s / 2), s, s, fc="#e7f5ff", ec=INK, lw=1.0, zorder=6))
    ax.plot([x - s / 2, x + s / 2], [y - s / 2, y + s / 2], color=INK, lw=1.0, zorder=7)


def squeezer(x, y, lab):
    ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.36), 1.1, 0.72, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=INK, lw=1.0, zorder=6))
    ax.add_patch(Ellipse((x, y), 0.22, 0.56, fc=FILL["att"], ec=ACCENT, lw=1.0, zorder=7))
    ax.text(x, y - 0.55, lab, ha="center", va="top", fontsize=10.5, color=MUTED, zorder=7)


def loop(x0, x1, y0, y1, lab):
    beam([(x0, y0), (x0, y1), (x1, y1), (x1, y0)], lw=5)
    ax.text((x0 + x1) / 2, y1 + 0.22, lab, ha="center", va="bottom", fontsize=11.0, color=INK, zorder=7,
            linespacing=1.2)


# (1) light: two squeezers, then the short and the long delay
yb = 12.55
squeezer(11.55, yb, "squeezed\nlight")
squeezer(13.0, 14.05, "")
ax.text(12.35, 14.05, "squeezed\nlight", ha="right", va="center", fontsize=10.5, color=MUTED, zorder=7)
beam([(12.1, yb), (21.3, yb)])
beam([(13.0, 13.69), (13.0, yb)])
for x in (13.0, 14.3, 15.2, 16.5, 18.6):
    splitter(x, yb)
loop(14.3, 15.2, yb + 0.17, 13.55, "short delay\n1 bin")
loop(16.5, 18.6, yb + 0.17, 14.05, "long delay\n$N$ bins")
HUE = plt.get_cmap("twilight_shifted")
for k, x in enumerate(np.linspace(19.0, 20.75, 7)):
    ax.add_patch(Ellipse((x, yb), 0.13, 0.5, fc=HUE(((k * 0.83) % 1)), ec=INK, lw=0.5, zorder=8))
ax.text(21.1, yb - 0.55, "entangled bins, 10 ns each", ha="right", va="top", fontsize=10.75, color=MUTED, zorder=7)
beam([(21.3, yb), (23.55, yb), (23.55, 11.0)])
beam([(21.3, yb), (21.3, 11.0)])
splitter(21.3, yb)

# (2) two homodynes; the FPGA sets each one's phase, bin by bin
yh = 10.15
for x, lab, mo, side in ((21.3, r"$\arg a$", r"$\boldsymbol{m}_k$", -1), (23.55, r"$-\arg b$", r"$\boldsymbol{m}_{k+1}$", 1)):
    ax.add_patch(FancyBboxPatch((x - 1.0, yh - 0.62), 2.0, 1.24, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=ACCENT, lw=1.3, zorder=6))
    meter(x - 0.5, yh - 0.12, r=0.28, lw=1.5)
    ax.text(x + 0.4, yh - 0.05, lab, ha="center", va="center", fontsize=12.0, color=INK, zorder=7)
    ax.text(x, yh + 0.42, "4 homodynes", ha="center", va="center", fontsize=10.25, color=MUTED, zorder=7)
    arrow(x, yh - 0.62, x, 6.55)
    ax.text(x + 0.12 * side, 7.45, mo, ha="left" if side > 0 else "right", va="center", fontsize=13.12, color=INK, zorder=7)
    ax.add_patch(FancyBboxPatch((x - 1.55 - 0.32, yh - 1.45 - 0.25), 0.64, 0.5, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fff4e6", ec=ACCENT, lw=1.1, zorder=6))
    ax.text(x - 1.55, yh - 1.45, r"$\theta$", ha="center", va="center", fontsize=12.5, color=ACCENT, zorder=7)
    ax.plot([x - 1.55, x - 1.55, x - 1.0], [yh - 1.2, yh - 0.25, yh - 0.25], color=ACCENT, lw=1.3, zorder=5)
    ax.plot([x - 1.55, x - 1.55], [yh - 1.7, 6.55], color=ACCENT, lw=1.0, ls=(0, (3, 2)), zorder=5)
ax.text(19.55, 7.25, "machine setting\n" + r"$\theta=\pi/2-\alpha$," + "\nset per bin", ha="right", va="center", fontsize=10.5,
        color=ACCENT, zorder=7, linespacing=1.25)

# (3) what the light gives: one product per linked pair
tx = 10.85
ax.add_patch(FancyBboxPatch((tx, 7.1), 7.0, 4.15, boxstyle="round,pad=0,rounding_size=0.25", fc=FILL["att"], ec="none",
                            alpha=0.55, zorder=4))
ax.text(tx + 0.3, 10.8, "read from light: correlation terms only", fontsize=13.12, fontweight="bold", color=ACCENT, va="center", zorder=7)
ax.text(tx + 0.3, 10.2, r"linked bins $k$, $k{+}1$, at $\alpha=\arg a$ and $-\arg b$:", fontsize=11.5, color=INK,
        va="center", zorder=7)
ax.text(tx + 3.5, 9.55, r"$\langle m\,m'\rangle=-c\,\cos(\arg a-\arg b)$", fontsize=13.75, color=INK, va="center",
        ha="center", zorder=7)
for k, (t1, t2) in enumerate((("readout (e-SNLI)", r"$a=x_t,\ b=x_u$"), ("MLP", r"$a=W_1h,\ b=W_2h$"),
                              ("attention", r"$a=k_j,\ b=q_i$"))):
    yy = 8.85 - 0.48 * k
    ax.text(tx + 0.45, yy, t1, fontsize=11.75, fontweight="bold", color=INK, va="center", zorder=7)
    ax.text(tx + 3.4, yy, t2, fontsize=11.75, color=MUTED, va="center", zorder=7)
ax.text(tx + 0.3, 7.45, "$c$: known strength of the link", fontsize=10.5, color=MUTED, va="center", zorder=7)

# (4) the computer: averages, magnitudes, the rest of the model, and the next angles
box(5.2, 2.6, "FPGA and computer", r"inverse four-splitter: $m$ from $\boldsymbol{m}_k$, $m'$ from $\boldsymbol{m}_{k+1}$" + "\n" +
    r"mean of $m\,m'$ over $n$, times $-|a||b|/c$ $=$ Re$(a\,b^{*})$" +
    "\nsquares, row sums, matrices, residuals\nnext angles, bin by bin", "comb", x=21.15, w=6.9, fs=13.5)
for x in (21.3 - 1.55, 23.55 - 1.55):
    arrow(x, 6.5, x, 6.7, color=ACCENT)
# sampled outcomes, one panel per angle difference
rng = np.random.default_rng(1)
s_, a_ = 0.5 * 10 ** -0.5, 0.5 * 10
V, C = (a_ + s_) / 2, (a_ - s_) / 2
for k, (d, lab) in enumerate(((0, r"$\Delta=0$"), (90, r"$\Delta=90°$"), (180, r"$\Delta=180°$"))):
    cx, cy, R = 12.0 + 1.75 * k, 4.75, 0.72
    cov = -C * math.cos(math.radians(d))
    m = rng.multivariate_normal([0, 0], [[V, cov], [cov, V]], 220) / (2.6 * V ** 0.5)
    m = m[np.abs(m).max(1) < 1]
    for dx, dy in ((R, 0), (0, R)):
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=LINE, lw=0.9, zorder=4)
    ax.scatter(cx + R * m[:, 0], cy + R * m[:, 1], s=2.0, color=ACCENT, alpha=0.55, lw=0, zorder=5)
    ax.text(cx, cy + R + 0.3, lab, ha="center", fontsize=11.25, color=INK, zorder=5)
ax.text(13.75, 3.45, r"$m'$ against $m$;  $\Delta=\arg a-\arg b$", ha="center", va="center", fontsize=11.0,
        color=MUTED, zorder=5)
# what the figure says, in four lines
pts = (("Data enter as angles", "the light is the same for every input"),
       ("One law for every product", "attention, MLP and readout, read the same way"),
       ("Exact evidence", "noiseless model: word evidence sums to $P_g-b_g$"),
       ("Trained with the light's noise", "the exact law of $n$ readings at test"))
for k, (h, t) in enumerate(pts):
    x, y = 10.85 + 7.0 * (k % 2), 2.95 - 1.0 * (k // 2)
    ax.plot([x, x], [y - 0.62, y + 0.2], color=ACCENT, lw=2.6, solid_capstyle="butt", zorder=5)
    ax.text(x + 0.2, y, h, fontsize=12.0, fontweight="bold", color=INK, va="center", zorder=5)
    ax.text(x + 0.2, y - 0.4, t, fontsize=10.75, color=MUTED, va="center", zorder=5)
meter(10.75, 0.55)
ax.text(11.1, 0.62, r"only its correlation terms $\mathrm{Re}(a\,b^*)$ are read by homodyne (simulated); the rest on the computer",
        fontsize=10.75, color=MUTED, va="center")
Y1n = TOP + 0.1                                                     # crop to what is drawn
if S != 1:                                                           # text, markers and lines grow with the machine
    import matplotlib.text as mtext
    for t in ax.findobj(mtext.Text):
        t.set_fontsize(t.get_fontsize() * S)
    for c in ax.collections:
        c.set_sizes([z * S * S for z in c.get_sizes()]) if len(c.get_sizes()) else None
    for l in ax.lines:
        l.set_linewidth(l.get_linewidth() * S)
    for pa in ax.patches:
        pa.set_linewidth(pa.get_linewidth() * S)
ax_model.set_ylim(0, Y1n), ax.set_ylim(MC - TOP / 2 / S, MC + (Y1n - TOP / 2) / S)
fig.set_size_inches(XMn * U, Y1n * U)
for e in ("png", "pdf"):
    fig.savefig(f"{out}.{e}", dpi=300, bbox_inches="tight", pad_inches=0.05)
print(f"wrote {out}.png / .pdf")
