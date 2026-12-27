"""Writes demo.ipynb and train.ipynb (run from demo/: python make_notebooks.py). The notebooks are the product; this
script only keeps their cells in one readable place."""
import json

META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": False}, "accelerator": "GPU", "gpuClass": "standard"}

SETUP = '''#@title Setup (run this first)
# Get the code (in Colab: a fresh copy of the repository; when opened from a clone: that clone)
import os, sys, subprocess
if os.path.exists("homodyne.py"):
    ROOT = ".."
elif os.path.exists("demo/homodyne.py"):
    ROOT = "."
else:
    if not os.path.exists("homodyne-transformer/.git"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/stein-research/homodyne-transformer"], check=True)
    ROOT = "homodyne-transformer"
ROOT = os.path.abspath(ROOT)
sys.path.insert(0, os.path.join(ROOT, "demo"))
import homodyne as hd'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def save(name, cells):
    json.dump({"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 0}, open(name, "w"), indent=1)
    print("wrote", name)


demo = [
    md(r'''
# Homodyne correlations as transformer products

A transformer whose products are read from light. On a time-domain cluster state, two neighbouring 10 ns time bins
form a **link**; read by homodyne detectors set to the angles $\arg a$ and $-\arg b$, its two outcomes $m, m'$ satisfy

$$\langle m\,m'\rangle = -c\,\cos(\arg a - \arg b),$$

so the mean of $n$ readings, times $-|a||b|/c$, estimates $\mathrm{Re}(a\bar b)$: one product of the model. The
**TD-Born Transformer** reads every product of its attention, MLP and readout this way; the rest (squares, sums,
matrices) is on the computer. Everything here is simulation: no quantum or optical hardware is used. From the paper
*Homodyne Correlations as Transformer Products on a Time-Domain Cluster State*. Runs on a CPU in a few seconds a cell.
'''),
    code(SETUP),
    md(r'''
## 1. One link, drawn from the light

Two squeezed modes (5 dB below the vacuum, 10 dB above in the other quadrature) meet on a 50:50 beam splitter, and
each output is read by homodyne. The points are means over Gaussian draws of the light itself; the line is the law.
At $\Delta = 0$ the outcomes are anti-correlated, at $90°$ independent, at $180°$ correlated.
'''),
    code('''delta, mean = hd.link_law(shots=4000, seed=0)'''),
    md(r'''
## 2. A sentence pair, read from light

The first e-SNLI test pair (Appendix C of the paper). The cell downloads the e-SNLI test split (7 MB) and checks its
SHA-256. Every product is the mean of 10 link readings, over 50 independent draws. The noiseless probabilities should
read `0.0239 0.0149 0.9612`, and the pair should need 102,660 products: 2,054 steps of 101 time bins, 2.07 ms for one
reading of each at 10 ns a bin (one shot of each; the 10 readings take ten such passes).
'''),
    code('''pairs = hd.test_pairs()
premise, hypothesis, gold = pairs[0]
m = hd.load("td")                       # trained with the links' noise, seed 0
r = hd.read(m, premise, hypothesis, shots=10, draws=50, seed=0)
print("noiseless", r["exact"].round(4), "(paper: [0.0239 0.0149 0.9612]) | gold:", gold, "| checksum", r["checksum"])
hd.show(r)'''),
    md(r'''
The model is wrong here (the gold label is *neutral*); the light gives the model's own answer in almost every draw.
The original Born Transformer, trained without the links' noise and reading its attention at two settings, is far
less steady at 10 readings:
'''),
    code('''hd.show(hd.read(hd.load("original"), premise, hypothesis, shots=10))'''),
    md('''
## 3. Your own pair

Change the sentences or the number of readings and run again.
'''),
    code('''PREMISE = "A man plays a guitar on a stage in front of a crowd."  #@param {type:"string"}
HYPOTHESIS = "A man is performing music."  #@param {type:"string"}
SHOTS = 10  #@param [3, 10, 20, 40, 100]
MODEL = "td"  #@param ["td", "both", "plain", "original"]
hd.show(hd.read(hd.load(MODEL), PREMISE, HYPOTHESIS, shots=SHOTS))'''),
    md(r'''
## 4. Over the test set

The paper's Figure 4, from the saved tests in `results/` (`src/evaluation/step5_test.py` for e-SNLI,
`src/core/td_lm.py test` for TinyStories): accuracy against readings per product, three seeds each.
'''),
    code('''from IPython.display import Image
Image(os.path.join(ROOT, "figures", "results.png"), width=900)'''),
    md(r'''
## 5. Writing, read from light

A TinyStories word model (8,192 words), trained with the links' noise, writes 50 words with every attention and MLP
product read from 10 link readings (temperature 0.8, seed 0). The first story should match Appendix D of the paper,
which begins "Once upon a time, there was a little boy named Tim. He had a cat."
'''),
    code('''PROMPT = "Once upon a time, there was a little"  #@param {type:"string"}
SEED = 0  #@param {type:"integer"}
print(hd.story(PROMPT, shots=10, seed=SEED))'''),
]

train = [
    md(r'''
# Train a TD-Born Transformer on e-SNLI

Train the paper's model with the links' noise (every product a mean of 40 link readings in training, the readout read
as word pairs), then read the test set from light at a few readings. The paper trains for 20 epochs (about 6 minutes
an epoch on a laptop GPU); the default here is 2. The data cell downloads e-SNLI (about 200 MB) from its repository
and checks every file's SHA-256 against `data/SHA256SUMS`. Use a GPU runtime.
'''),
    code(SETUP),
    code('''#@title Data (downloads e-SNLI, about 200 MB, once, and checks it)
hd.esnli.fetch()
print("e-SNLI ready, SHA-256 checked")'''),
    code('''#@title Train
MODEL = "NativeBorn-n40links-ap-pr"  #@param ["NativeBorn-n40links-ap-pr", "NativeBorn-n40both-ap-pr", "NativeBorn-ap", "NativeBorn-n40links-ap-rope-pr"]
# n40links: one setting, trained with link noise (the paper's model); n40both: two settings; ap: no noise; rope: rotary
EPOCHS = 2  #@param {type:"integer"}
EPOCHS = int(os.environ.get("HT_EPOCHS", EPOCHS))   # a quick test can set HT_EPOCHS
SEED = 0  #@param {type:"integer"}
TAG = f"my_esnli_{MODEL}_s{SEED}_e{EPOCHS}"
cmd = [sys.executable, "-u", os.path.join("src", "core", "train_phase.py"), "--model", MODEL, "--data", "esnli",
       "--blocks", "2", "--epochs", str(EPOCHS), "--seed", str(SEED), "--tag", TAG]
with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
    for line in p.stdout:
        print(line, end="")
if p.returncode:
    raise RuntimeError("training failed")'''),
    md(r'''
## Read the test set from light

Accuracy on the first `N` test pairs with every product read from simulated links, at 3 to 100 readings
(`src/evaluation/step5_test.py`; the paper uses 2,048 pairs).
'''),
    code('''N = 512  #@param {type:"integer"}
out = subprocess.run([sys.executable, os.path.join("src", "evaluation", "step5_test.py"), TAG, "--n", str(N)],
                     cwd=ROOT, capture_output=True, text=True)
print(out.stdout[-3000:] or out.stderr[-3000:])'''),
    md('''
## Your own pair
'''),
    code('''mine = hd.load(TAG)
hd.show(hd.read(mine, "A man plays a guitar on a stage in front of a crowd.", "A man is performing music.", shots=10))'''),
]

save("demo.ipynb", demo)
save("train.ipynb", train)
