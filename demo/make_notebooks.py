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
elif os.path.exists("homodyne-transformer/.git"):      # a runtime that already has the code: bring it up to date
    subprocess.run(["git", "-C", "homodyne-transformer", "pull", "-q"], check=True)
    ROOT = "homodyne-transformer"
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/stein-research/homodyne-transformer"], check=True)
    ROOT = "homodyne-transformer"
ROOT = os.path.abspath(ROOT)
sys.path.insert(0, os.path.join(ROOT, "demo"))
try:
    from google.colab import output
    output.enable_custom_widget_manager()
except ImportError:
    pass
import homodyne as hd, ui
print("ready")'''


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
# Homodyne correlations as transformer products: interactive demo

A transformer whose products are read from light. On a time-domain cluster state, two neighbouring 10 ns time bins
form a **link**; read by homodyne detectors set to the angles $\arg a$ and $-\arg b$, its two outcomes $m, m'$ satisfy

$$\langle m\,m'\rangle = -c\,\cos(\arg a - \arg b),$$

so the mean of $n$ readings, times $-|a||b|/c$, gives $\mathrm{Re}(a\bar b)$: one product of the model. The
**TD-Born Transformer** reads every product of its attention, MLP and readout this way; the rest is on the computer.
Everything here is simulated, from the paper *Homodyne Correlations as Transformer Products on a Time-Domain Cluster
State*. No training: the trained models come with the repository. Runs on a CPU; run the cells in order.
'''),
    code(SETUP),
    md(r'''
## 1. One link

Move the two detector angles. Each dot is one reading of the two outcomes; their mean product follows the law.
'''),
    code('''#@title One link, drawn from the light
ui.link()'''),
    md(r'''
## 2. A sentence pair, read from light

Is the hypothesis **entailed** by the premise, **neutral**, or a **contradiction** (e-SNLI)? Step through the test
pairs with **◀ prev / next ▶**, draw one with **random**, or type your own and press **Read from light**. Choose the
model and the readings per product. You get:

- the noiseless answer, and how often the light gives the same answer over 50 independent draws;
- per class, the noiseless probability (bar) and the probability read from light (black: mean and 10–90 % range);
- the exact word evidence of the noiseless model (red for its answer, blue against), which sums to $P - b$;
- how many products the pair sends to the light, and how long one reading of each takes at 10 ns a bin.

Try the **original model** (trained without the links' noise, two detector settings) at 10 readings, then the
TD-Born Transformer. The first time, the cell downloads the e-SNLI test split (7 MB) and checks its SHA-256.
'''),
    code('''#@title The demo
ui.demo()'''),
    md(r'''
## 3. A story, read from light

A TinyStories word model (8,192 words) writes 50 words with every attention and MLP product read from the chosen
number of readings. With 10 readings, the model trained with the links' noise keeps writing; the one trained without
it loses the thread far sooner (Table 3: 42.2 % against 27.9 % next-word accuracy at 10 readings). Seed 0 and the first prompt give the first story of Appendix D of the paper.
'''),
    code('''#@title Write a story
ui.story()'''),
    md(r'''
## 4. Over the test set

The paper's Figure 4, from the saved tests in `results/`: accuracy against readings per product, three seeds each.
'''),
    code('''from IPython.display import Image
Image(os.path.join(ROOT, "figures", "results.png"), width=900)'''),
    md(r'''
## Without widgets: check against the paper

The first test pair in plain code. The noiseless probabilities should read `0.0239 0.0149 0.9612`, and the pair
should need 102,660 products: 2,054 steps of 101 time bins, 2.07 ms for one reading of each (Appendix C).
'''),
    code('''premise, hypothesis, gold = hd.test_pairs()[0]
r = hd.read(hd.load("td"), premise, hypothesis, shots=10, draws=50, seed=0)
print("noiseless", r["exact"].round(4), "(paper: [0.0239 0.0149 0.9612]) | checksum", r["checksum"])
print(f"{r['links']:,} products, {r['steps']:,} steps, {r['ms']:.2f} ms; same answer from light in {100 * r['agree']:.0f} % of draws")'''),
]

train = [
    md(r'''
# Train a TD-Born Transformer on e-SNLI, then read it from light

Train the paper's model with the links' noise (in training every product carries the noise of 40 link readings,
and the readout is read as word pairs), then read the test set and your own pairs from simulated light. The paper
trains on all 549,367 training pairs for 20 epochs (about 2 hours on a laptop GPU); the default here is a quick run,
100,000 pairs for 2 epochs, a few minutes on Colab's T4 GPU. The data cell downloads e-SNLI (about 200 MB) from its
repository and checks every file's SHA-256 against `data/SHA256SUMS`. While it trains, a bar shows the progress
and the time left, and the loss and accuracy are drawn after each epoch; Colab's Stop button stops it and keeps the
model as it was, to read in the demo below. Use a GPU runtime (Runtime ▸ Change runtime
type ▸ T4 GPU).
'''),
    code(SETUP),
    code('''#@title Data (downloads e-SNLI, about 200 MB, once, and checks it)
hd.esnli.fetch()
print("e-SNLI ready, SHA-256 checked")'''),
    code('''#@title Train
MODEL = "NativeBorn-n40links-ap-pr"  #@param ["NativeBorn-n40links-ap-pr", "NativeBorn-ap", "NativeBorn-n40both-ap-pr"]
# n40links: one detector setting, trained with link noise (the paper's model); ap alone: no noise; n40both: two settings
N_TRAIN = 100000  #@param {type:"integer"}
EPOCHS = 2  #@param {type:"integer"}
SEED = 0  #@param {type:"integer"}
N_TRAIN = int(os.environ.get("HT_N_TRAIN", N_TRAIN))   # a quick test can set these
EPOCHS = int(os.environ.get("HT_EPOCHS", EPOCHS))
TAG = f"my_esnli_{MODEL}_n{N_TRAIN}_e{EPOCHS}_s{SEED}"
cmd = [sys.executable, "-u", os.path.join("src", "core", "train_phase.py"), "--model", MODEL, "--data", "esnli",
       "--blocks", "2", "--epochs", str(EPOCHS), "--seed", str(SEED), "--n-train", str(N_TRAIN), "--tag", TAG]
ui.train(cmd, ROOT)     # Stop (■) stops it and keeps the model as it was'''),
    md(r'''
## Read the test set from light

Accuracy on the first `N` test pairs with every product read from simulated links, at 3 to 100 readings
(`src/evaluation/step5_test.py`; the paper uses 2,048 pairs). The default quick run (2.5 minutes on a laptop GPU, under 3 on Colab's T4)
reached 57.6 % noiseless and 55.3 % at 10 readings on 512 pairs, against the paper's 77 % after 20 epochs on all
pairs; the pattern is the same: a model trained with the links' noise loses little at 10 readings.
'''),
    code('''N = 512  #@param {type:"integer"}
out = subprocess.run([sys.executable, os.path.join("src", "evaluation", "step5_test.py"), TAG, "--n", str(N)],
                     cwd=ROOT, capture_output=True, text=True)
print(out.stdout[-3000:] or out.stderr[-3000:])'''),
    md('''
## Your model in the demo

Your model is the first choice; the paper's models are there to compare.
'''),
    code('''#@title The demo, with your model
ui.demo(models=[("your model", TAG)] + ui.MODELS)'''),
]

save("demo.ipynb", demo)
save("train.ipynb", train)
