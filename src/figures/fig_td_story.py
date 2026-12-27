"""Figure: one prompt, three writers. The TD-Born Transformer's next-word model writes a story (TinyStories) noiseless, and with every
attention and MLP product read from simulated links at few readings, trained with the links' noise and not.
Sampling as td_story.py (p^(1/T), T = 0.8, <unk> banned), the same prompt and generator seed in every card.
Panels in the style of the e-SNLI example figure (fig_td_examples.py); the accuracies are the three-seed means of
results/td_lm_test_*.json at those readings.

    python fig_td_story.py [--seed 0] [--words 60] [--shots 10] [--out figures/td_story]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import glob
import json
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch

import td_lm
import tinywords

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic",
                     "mathtext.bf": "Latin Modern Sans:bold", "pdf.fonttype": 3})
FS = 12.8
INK, MUTED, LINE, ACCENT, PANEL, BLUE = "#2b2f36", "#495057", "#c9ced6", "#d9480f", "#f6f7f9", "#1c7ed6"
A = sys.argv[1:]
opt = lambda k, v: type(v)(A[A.index(k) + 1]) if k in A else v
SEED, WORDS, SHOTS = opt("--seed", 0), opt("--words", 60), opt("--shots", 10)
out = opt("--out", "figures/td_story")
PROMPT = "Once upon a time, there was a little"
torch.set_num_threads(4)
words, index = tinywords.vocab()


def write(tag, shots):
    m = td_lm.build().double().eval()
    m.load_state_dict(torch.load(td_lm.HERE / "results" / f"{tag}.pt", map_location="cpu"))
    if shots:
        m.noise, m.noise_in_eval = dict(shots=shots, simulate=True), True
    g = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    ids = [index.get(t, tinywords.UNK) for t in tinywords.tokens(PROMPT)]
    with torch.no_grad():
        for _ in range(WORDS):
            P = m.probs(torch.tensor([ids[-128:]]))[0, -1]
            P[[0, tinywords.UNK]] = 0
            P = P.clamp(min=0) ** (1 / 0.8)
            nxt = int(torch.multinomial(P / P.sum(), 1, generator=g))
            ids.append(nxt)
            if nxt == tinywords.EOS:
                break
    return tinywords.decode(ids, words).replace("\n\n", " ").strip()


def acc(pat, shots):
    rs = [json.load(open(f"results/td_lm_test_{pat}_s{s}.json")) for s in range(3)]
    get = lambda r: r["exact"]["accuracy"] if not shots else {x["shots"]: x["accuracy"] for x in r["rows"]}[shots]
    return 100 * np.mean([get(r) for r in rs])


CARDS = [("trained with link noise", "read without noise", "words_td_n40", 0, "#f4a27a"),
         ("trained with link noise", f"read from light, {SHOTS} readings per product", "words_td_n40", SHOTS, ACCENT),
         ("trained without noise", f"read from light, {SHOTS} readings per product", "words_td", SHOTS, BLUE)]
texts = [write(f"{p}_s0", s) for _, _, p, s, _ in CARDS]
for t in texts:
    print(t)

WRAP = 140
lines = [textwrap.wrap(t, WRAP) for t in texts]
heights = [1.25 + 0.62 * len(l) for l in lines]
H = sum(heights) + 0.5 * (len(lines) - 1)
fig = plt.figure(figsize=(12.0, 0.42 * H + 0.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100), ax.set_ylim(0, H), ax.axis("off")
y = H
for (who, how, pat, shots, col), l, h in zip(CARDS, lines, heights):
    ax.add_patch(FancyBboxPatch((0.3, y - h), 99.4, h, boxstyle="round,pad=0,rounding_size=0.35", fc=PANEL, ec=LINE,
                                lw=0.9))
    ax.add_patch(FancyBboxPatch((0.3, y - h), 0.9, h, boxstyle="round,pad=0,rounding_size=0.3", fc=col, ec="none"))
    t0 = ax.text(2.5, y - 0.55, "TD-Born Transformer, " + who + ",", fontsize=FS + 0.6, color=INK, va="center")
    x1 = t0.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted()).x1
    ax.text(x1 + 0.8, y - 0.55, how, fontsize=FS + 0.6, fontweight="bold", color=col if shots else INK, va="center")
    ax.text(98.5, y - 0.55, f"test accuracy {acc(pat, shots):.1f} %", fontsize=FS, color=col, va="center", ha="right")
    yy = y - 1.3
    first = True
    for line in l:
        if first and line.startswith(PROMPT):
            t = ax.text(2.5, yy, PROMPT, fontsize=FS, color=INK, style="italic", va="center")
            bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
            ax.text(bb.x1 + 0.7, yy, line[len(PROMPT):].strip(), fontsize=FS, color=INK, va="center")
        else:
            ax.text(2.5, yy, line, fontsize=FS, color=INK, va="center")
        first = False
        yy -= 0.62
    y -= h + 0.5
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
print(f"wrote {out}.png / .pdf")
