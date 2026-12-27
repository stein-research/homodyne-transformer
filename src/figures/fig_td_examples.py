"""Figure: the TD-Born Transformer on e-SNLI test pairs, read from simulated light. Layout of Reading Why's fig_examples.py.

python fig_td_examples.py [TAG] [--shots 10] [--draws 50] [--out figures/td_esnli_examples]
                                       # the paper: esnli_NativeBorn-n40links-ap-pr_b2_s0_e20 (noise-trained, seed 0)

Picks, as Reading Why's figure does, the first short pair (at most 18 tokens, 2+ highlighted words) of each gold
class that the noiseless model gets right, and the first one it gets wrong. Words are shaded by their exact evidence
for the noiseless model's answer (denominators held; it sums to P_answer - b_answer). The bars are the noiseless
probabilities; the black ticks are the mean, and the thin line the 10-90 % range, of the probabilities when every
product is read from simulated links at --shots readings, over --draws independent draws (native_model.py,
simulate=True, as step5_test.py). The header gives how often the light's answer is the noiseless one.
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import glob
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

# the style of fig_arch.py: Latin Modern Sans, its ink, line and accent colours
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})
FS = 12.8                                                      # every text; prints >= 6.5 pt at \linewidth
plt.rcParams["font.size"] = FS
INK, MUTED, LINE, ACCENT, PANEL = "#2b2f36", "#495057", "#c9ced6", "#d9480f", "#f6f7f9"
GOOD, BAD, AGAINST = "#2f7d4f", "#c92a2a", "#c0504d"

from load_phase import load
from esnli import SEP  # noqa: E402  (load_phase sets the path)
from evidence import evidence

A = sys.argv[1:]
opt = lambda k, v: type(v)(A[A.index(k) + 1]) if k in A else v
tag = ([a for i, a in enumerate(A) if not a.startswith("--") and (i == 0 or not A[i - 1].startswith("--"))]
       or ["esnli_NativeBorn-n40links-ap-pr_b2_s0_e20"])[0]
SHOTS, DRAWS = opt("--shots", 10), opt("--draws", 50)
out = opt("--out", "figures/td_esnli_examples")
model, d, _ = load(tag)
model.noise_in_eval = False
words, classes = d["words"], d["classes"]
x, y, gt = d["x_test"], d["y_test"], d["gt_test"]
n_tok = (x != 0).sum(1)
cand = np.where((n_tok <= 18) & (gt.sum(1) >= 2))[0][:600]
with torch.no_grad():
    p = model(torch.tensor(x[cand])).numpy()
pred = p.argmax(1)
picks = []
for c in range(len(classes)):
    picks += [i for i, (yy, pp) in enumerate(zip(y[cand], pred)) if yy == c and pp == c][:1]
picks += [i for i, (yy, pp) in enumerate(zip(y[cand], pred)) if yy != pp][:1]
ev, full, zero = evidence(model, torch.tensor(x[cand[picks]]), torch.tensor(pred[picks]))
ev = ev.detach().numpy()
model.noise_in_eval = True
model.noise = dict(shots=SHOTS, gain=None, simulate=True, readout="pairs")
xs = torch.tensor(x[cand[picks]])
torch.manual_seed(1)
with torch.no_grad():
    pl = np.stack([model(xs).numpy() for _ in range(DRAWS)])          # draws x pairs x classes
model.noise_in_eval = False
for r in range(len(picks)):
    assert abs(ev[r].sum() - float(full[r] - zero[r])) < 1e-9

cmap = LinearSegmentedColormap.from_list("evidence", ["#08306b", "#1f78d1", "#9cc9f5", "#f7f7f7", "#f9a77e", "#e8431c", "#7f0d0d"])   # Seeing Why's: blue against, red for
# the panels are as wide as their longest line of words (or the header), plus a margin; text keeps its size
def line_end(i):
    sep, end = int(np.where(x[i] == SEP)[0][0]), 14.0
    for span in (range(0, sep), range(sep + 1, n_tok[i])):
        xx = 14.0 + sum(1.25 * len(words[x[i, t]]) + 1.8 for t in span if any(ch.isalnum() for ch in words[x[i, t]]))
        end = max(end, xx)
    return end
R = max([line_end(cand[k]) for k in picks] + [34 + 1.1 * len(f"x  wrong: the answer is {c}") for c in classes]) + 3.6
PW = 0.74 * R / 100                                            # panel width as a figure fraction at the old scale
FW = 0.01 + PW + 0.125 + 0.16 + 0.02                           # figure width used, in old figure fractions
fig = plt.figure(figsize=(12 * FW, 2.0 * len(picks) + 1.2))
H = 1.0 / (len(picks) + 0.6)
for r, k in enumerate(picks):
    i = cand[k]
    lim = np.abs(ev[r]).max()
    norm = TwoSlopeNorm(0, -lim, lim)
    top = 1 - r * H - 0.02
    ok = pred[k] == y[i]
    ax = fig.add_axes([0.01 / FW, top - H + 0.03, PW / FW, H - 0.03])
    ax.set_xlim(0, R), ax.set_ylim(0, 3.2), ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0.1), R, 3.0, boxstyle="round,pad=0,rounding_size=0.35",
                                fc=PANEL, ec=LINE, lw=0.9))
    ax.text(1.8, 2.72, "model answer", fontsize=FS, va="center", color=MUTED)
    ax.text(14.6, 2.72, classes[pred[k]], fontsize=FS + 1.6, fontweight="bold", va="center", color=INK)
    ax.text(34, 2.72, ("\u2713  correct" if ok else f"\u2717  wrong: the answer is {classes[y[i]]}"), fontsize=FS,
            va="center", color=GOOD if ok else BAD)
    same = int((pl[:, r].argmax(1) == pred[k]).sum())
    sep = int(np.where(x[i] == SEP)[0][0])
    for line, (lab, span) in enumerate((("Premise", range(0, sep)), ("Hypothesis", range(sep + 1, n_tok[i])))):
        yy = 1.85 - line * 1.05
        ax.text(1.8, yy, lab.lower(), fontsize=FS, color=MUTED, va="center", style="italic")
        xx = 14.0
        for t in span:
            w = words[x[i, t]]
            if not any(ch.isalnum() for ch in w):
                continue
            width = 1.25 * len(w) + 1.8
            ax.add_patch(FancyBboxPatch((xx, yy - 0.3), width - 0.5, 0.6, boxstyle="round,pad=0,rounding_size=0.15",
                                        fc=cmap(norm(ev[r, t])), ec="none"))
            ax.text(xx + (width - 0.5) / 2, yy, w, ha="center", va="center", fontsize=FS,
                    color="white" if abs(ev[r, t]) > 0.6 * lim else INK)
            if gt[i, t]:
                ax.plot(xx + (width - 0.5) / 2, yy - 0.45, "o", ms=3.2, color=INK)
            xx += width
    bx = fig.add_axes([(0.01 + PW + 0.125) / FW, top - H + 0.06, 0.16 / FW, H - 0.09])
    cols = [ACCENT if c == pred[k] else LINE for c in range(len(classes))]
    bx.barh(range(len(classes)), p[k], color=cols, height=0.62)
    bx.set_yticks(range(len(classes)), classes, fontsize=FS, color=INK)
    bx.invert_yaxis()
    bx.set_xlim(0, 1), bx.set_xticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=FS, color=MUTED)
    hi90 = np.percentile(pl[:, r], 90, 0)
    for c in range(len(classes)):
        inside = p[k][c] > 0.6
        bx.text(0.03 if inside else max(p[k][c], hi90[c]) + 0.03, c, f"{p[k][c]:.2f}", va="center", fontsize=FS,
                ha="left", color="white" if inside else INK)
    lo, hi, mu = np.percentile(pl[:, r], 10, 0), np.percentile(pl[:, r], 90, 0), pl[:, r].mean(0)
    for c in range(len(classes)):
        bx.plot([lo[c], hi[c]], [c, c], color=INK, lw=1.0, zorder=5)
        bx.plot([mu[c]], [c], marker="|", ms=13, mew=2.2, color=INK, zorder=6)
    bx.spines[["top", "right"]].set_visible(False)
    bx.spines[["left", "bottom"]].set_color(LINE)
    bx.tick_params(colors=MUTED, length=2.5)
    bx.set_title((f"$P_g$: noiseless (bars), from light (ticks)\n" if r == 0 else "")
                 + f"same answer from light: {same} of {DRAWS}", fontsize=FS - 1 if r else FS, color=MUTED if r else INK)

lx = fig.add_axes([0.01 / FW, 0.0, 1 - 0.02 / FW, 0.6 * H])
lx.set_xlim(0, 100), lx.set_ylim(0, 1), lx.axis("off")
rend = fig.canvas.get_renderer()
def after(t, gap):                                             # the x (axes units) just past text t, plus a gap
    bb = t.get_window_extent(rend).transformed(lx.transData.inverted())
    return bb.x1 + gap
xx = 1
for v, txt in ((0.8, "word pushed the model towards its answer"), (-0.8, "word pushed it away from its answer")):
    lx.add_patch(FancyBboxPatch((xx, 0.55), 3 / FW, 0.25, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=cmap(TwoSlopeNorm(0, -1, 1)(v)), ec="none"))
    xx = after(lx.text(xx + 4 / FW, 0.675, txt + " (darker = more)", fontsize=FS, va="center", color=INK), 3 / FW)
lx.plot(1.6, 0.4, "o", ms=4, color=INK)
lx.text(1 + 2.5 / FW, 0.4, "an annotator marked this word as the reason", fontsize=FS, va="center", color=INK)
lx.text(1, 0.12, "Evidence: noiseless model, exact (it adds up to $P_g - b_g$, the answer's probability above its no-information share).\nTicks: mean over "
        f"{DRAWS} sets of random draws from simulated links at {SHOTS} readings per product; lines: 10-90 % of them.",
        fontsize=FS, color=MUTED, va="center")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
print(f"wrote {out}.png / .pdf; test indices {[int(cand[k]) for k in picks]}")
