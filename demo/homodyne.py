"""The demo's engine: the TD-Born Transformer reads an e-SNLI sentence pair with every product of its attention, MLP
and readout taken from simulated links of a time-domain cluster state, n readings each.

    import homodyne as hd
    m = hd.load("td")                                     # noise-trained, seed 0 (the paper's main model)
    r = hd.read(m, "A man plays a guitar on stage.", "A man is performing music.", shots=10)
    hd.show(r)

A link is two neighbouring time bins of the cluster state, read by homodyne at the angles arg a and -arg b. Its
outcomes m, m' satisfy <m m'> = -c cos(arg a - arg b), so the mean of n readings, times -|a||b|/c, estimates
Re(a conj b): one product of the transformer. Here every reading is drawn from that law (src/core/native_model.py,
link_shots, the exact distribution of the mean of n readings); link_law() draws the light itself instead.
Everything runs on the CPU in float64, so the numbers do not depend on the machine.
"""
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = sorted(os.path.join(ROOT, "src", g) for g in os.listdir(os.path.join(ROOT, "src"))   # its folders
                      if os.path.isdir(os.path.join(ROOT, "src", g)) and g != "__pycache__")
import native_model                     # noqa: E402  (registers TD-Born, sets the path to vendor/reading_why)
import data as _tok                     # noqa: E402  (Reading Why's tokenizer)
import esnli                            # noqa: E402
import models                           # noqa: E402
from step4_const import A_RES, S_RES    # noqa: E402

LABELS = esnli.LABELS
MAX_LEN = 64
RUNS = {"td": "esnli_NativeBorn-n40links-ap-pr_b2_s0_e20",       # one setting, trained with the links' noise
        "both": "esnli_NativeBorn-n40both-ap-pr_b2_s0_e20",      # two settings (Re and Im), trained with it
        "plain": "esnli_NativeBorn-ap_b2_s0_e20",                # one setting, trained without noise
        "original": "esnli_Born-ap_b2_s0_e20"}                   # the earlier Born Transformer, both settings, no noise
NAMES = {"td": "TD-Born, trained with link noise", "both": "two settings, trained with link noise",
         "plain": "TD-Born, trained without noise", "original": "original model (two settings, no noise)"}
WORDS = json.load(open(os.path.join(ROOT, "results", "esnli_vocab.json")))
WID = {w: i for i, w in enumerate(WORDS)}
LINK_C = (A_RES - S_RES) / 2          # the link's covariance strength c (5 dB squeezed resource, hbar = 1)
BINS, BIN_NS = 101, 10                # time bins a step, 10 ns each; a link uses two neighbouring bins
torch.set_default_dtype(torch.float64)


def load(name="td"):
    """A trained e-SNLI model: "td", "both", "plain" or "original" (seed 0), or the tag of a run in results/."""
    tag = RUNS.get(name, name)
    cfg = json.load(open(os.path.join(ROOT, "results", f"{tag}.json")))
    original = cfg["model"].startswith("Born")
    m = models.build("NativeBorn-ap" if original else cfg["model"], len(WORDS), len(LABELS), blocks=cfg["blocks"],
                     max_len=MAX_LEN)
    m.load_state_dict(torch.load(os.path.join(ROOT, "results", f"{tag}.pt"), map_location="cpu"))
    if original:
        m.re_only = False                                          # its attention reads Re and Im: two settings
    m.double().eval()
    m.noise, m.noise_in_eval = None, False
    m.tag, m.label = tag, NAMES.get(name, tag)
    return m


def encode(premise, hypothesis):
    """(ids [1, n], tokens): premise <sep> hypothesis, lower-cased, at most 64 tokens; unknown words are <unk>."""
    toks = (_tok.tokenize(premise) + ["<sep>"] + _tok.tokenize(hypothesis))[:MAX_LEN]
    return torch.tensor([[WID.get(t, esnli.UNK) for t in toks]]), toks


def _noise(shots):
    return dict(shots=shots, gain=None, simulate=True, readout="pairs")


def count(m, ids):
    """Products the pair sends to the light, by kind, and the lattice program they make: one link (two bins) per
    reading of a product, 50 links in a step of 101 bins, 10 ns a bin (Appendix C)."""
    native_model.RECORD = []
    m.noise, m.noise_in_eval = _noise(1), True
    with torch.no_grad():
        m(ids)
    rec, native_model.RECORD = native_model.RECORD, None
    m.noise, m.noise_in_eval = None, False
    kinds = {}
    for kind, a, _ in rec:
        kinds[kind] = kinds.get(kind, 0) + len(a)
    links = sum(kinds.values())
    steps = math.ceil(links / (BINS // 2))
    return dict(kinds=kinds, links=links, steps=steps, bins=steps * BINS, ms=steps * BINS * BIN_NS * 1e-6)


def read(m, premise, hypothesis=None, shots=10, draws=50, seed=0):
    """Read a pair: the noiseless probabilities, and `draws` independent readings of the whole pair in which every
    product is the mean of `shots` link readings. premise may also be ids from encode()."""
    ids, toks = encode(premise, hypothesis) if isinstance(premise, str) else (premise, None)
    with torch.no_grad():
        p0 = m(ids)[0].numpy()
        torch.manual_seed(seed)
        m.noise, m.noise_in_eval = _noise(shots), True
        p = m(ids.repeat(draws, 1)).numpy()
        m.noise, m.noise_in_eval = None, False
    return dict(model=m.label, tokens=toks, exact=p0, draws=p, shots=shots, seed=seed,
                agree=float((p.argmax(1) == p0.argmax()).mean()), answer=LABELS[int(p0.argmax())],
                checksum=hashlib.sha256(np.round(p, 10).tobytes()).hexdigest()[:12], **count(m, ids))


def show(r, ax=None):
    """Bars: the noiseless probabilities. Black tick: the mean over the draws read from light; thin line: their
    10-90 % range."""
    import matplotlib.pyplot as plt
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
    cols = ["#2f7d4f", "#868e96", "#c92a2a"]
    y = np.arange(3)[::-1]
    ax.barh(y, r["exact"], color=cols, alpha=0.35, height=0.6)
    lo, mid, hi = np.quantile(r["draws"], [0.1, 0.5, 0.9], axis=0)
    mean = r["draws"].mean(0)
    ax.hlines(y, lo, hi, color="k", lw=1.2)
    ax.plot(mean, y, "k|", ms=16, mew=2.2)
    ax.set_yticks(y, LABELS)
    ax.set_xlim(0, 1)
    ax.set_xlabel("probability")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{r['model']}\nbars: noiseless; black: read from light at {r['shots']} readings per product, "
                 f"{len(r['draws'])} draws, same answer in {100 * r['agree']:.0f} %", fontsize=9, loc="left")
    if fig is not None:
        fig.tight_layout()
        plt.show()
    if r.get("tokens"):
        print(" ".join(r["tokens"]))
    k = r["kinds"]
    print(f"{r['links']:,} products ({', '.join(f'{v:,} {n}' for n, v in k.items())}); one reading of each: "
          f"{r['bins']:,} time bins ({r['steps']:,} steps of {BINS}), {r['ms']:.2f} ms at {BIN_NS} ns a bin")


def link_law(shots=4000, seed=0, show_plot=True):
    """The link drawn from the light itself (not from the law): two squeezed modes, x and p variances (S, A) and
    (A, S) (5 dB below and 10 dB above the vacuum), meet on a 50:50 beam splitter; each output is read by homodyne,
    one at alpha, the other at beta. Gaussian draws from the exact covariance; returns the angles and <m m'>, and
    plots them against -c cos(alpha + beta), with scatter plots at three angles."""
    rng = np.random.default_rng(seed)
    S, A = S_RES, A_RES
    cov_in = np.diag([S, A, A, S])                                  # (x1, p1, x2, p2)
    B = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]]) / math.sqrt(2)
    cov = B @ cov_in @ B.T
    q = rng.multivariate_normal(np.zeros(4), cov, size=shots)       # (xa, pa, xb, pb), shots draws
    delta = np.linspace(0, 2 * math.pi, 25)
    mean = []
    for d in delta:
        al, be = d / 2, d / 2                                      # alpha + beta = delta
        m1 = q[:, 0] * math.cos(al) + q[:, 1] * math.sin(al)
        m2 = q[:, 2] * math.cos(be) + q[:, 3] * math.sin(be)
        mean.append((m1 * m2).mean())
    mean = np.array(mean)
    if show_plot:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(11, 2.6), gridspec_kw=dict(width_ratios=[2.2, 1, 1, 1]))
        dd = np.linspace(0, 2 * math.pi, 200)
        axs[0].plot(dd, -LINK_C * np.cos(dd), color="#d9480f", lw=2, label="$-c\\,\\cos\\Delta$ (the law)")
        axs[0].plot(delta, mean, "ko", ms=4, label=f"mean of {shots:,} draws")
        axs[0].set_xlabel("$\\Delta = \\alpha+\\beta$, the two detector angles ($=\\arg a-\\arg b$)")
        axs[0].set_ylabel("$\\langle m\\,m'\\rangle$")
        axs[0].legend(fontsize=8, frameon=False)
        for ax, d, name in zip(axs[1:], (0, math.pi / 2, math.pi), ("0", "90°", "180°")):
            m1 = q[:800, 0] * math.cos(d / 2) + q[:800, 1] * math.sin(d / 2)
            m2 = q[:800, 2] * math.cos(d / 2) + q[:800, 3] * math.sin(d / 2)
            ax.plot(m1, m2, ".", ms=2, color="#d9480f", alpha=0.5)
            ax.set_title(f"$\\Delta$ = {name}", fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_aspect("equal")
            ax.set_xlabel("m"), ax.set_ylabel("m'")
        fig.tight_layout()
        plt.show()
    return delta, mean


def test_pairs():
    """The e-SNLI test split: [(premise, hypothesis, gold label)]. Downloads data/esnli/esnli_test.csv first (7 MB,
    checked by its SHA-256) when it is not there."""
    esnli.fetch(["esnli_test.csv"])
    out = []
    with open(os.path.join(esnli.DATA, "esnli_test.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["gold_label"] in LABELS:
                out.append((r["Sentence1"].strip(), r["Sentence2"].strip(), r["gold_label"]))
    return out


def story(prompt="Once upon a time, there was a little", tag="words_td_n40_s0", shots=10, words=50, seed=0,
          live=None):
    """A TinyStories model writes, every attention and MLP product read from simulated links at `shots` readings (0:
    noiseless), temperature 0.8 (src/evaluation/td_story.py). live(piece) is called with each new piece of text as it
    is written. The word models use the other code base (Writing Why's), so they run in their own process."""
    import json as _json
    import subprocess
    cmd = [sys.executable, "-u", os.path.join(ROOT, "src", "evaluation", "td_story.py"), tag, "--prompt", prompt,
           "--words", str(words), "--shots", str(shots), "--n", "1", "--seed", str(seed), "--live"]
    lines = []
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            if line.startswith("+"):
                if live:
                    live(_json.loads(line[1:]))
            else:
                lines.append(line)
        err = p.stderr.read()
    if p.returncode:
        raise RuntimeError(err[-2000:])
    return "".join(lines).split("\n", 1)[1].strip()
