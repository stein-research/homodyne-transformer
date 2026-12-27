# Running it locally, and reproducing the paper

Everything was run on one laptop (RTX 5050 Laptop GPU 8 GB, i5-13450HX, 16 GB RAM) with Python 3.12.3; the paper's
Table 4 gives the versions and the time of every training run. No quantum or optical hardware is used anywhere.

```bash
git clone https://github.com/stein-research/homodyne-transformer
cd homodyne-transformer
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Scripts are run from the repository's root; they read and write `results/`. The e-SNLI files are downloaded on first
use and checked (`data/README.md`); the TinyStories files are downloaded by hand into `data/tinystories/` and are
needed only to train or test the word models.

## The notebooks

[`demo/demo.ipynb`](../demo/demo.ipynb) and [`demo/train.ipynb`](../demo/train.ipynb) run from a clone as they are
(`jupyter lab demo/`). The demo checks itself against the paper: the noiseless probabilities and the number of
products of the first e-SNLI test pair (Appendix C), and the first story of Appendix D.

## Tables 2 and 3: accuracy read from light

```bash
python src/evaluation/step5_test.py esnli_NativeBorn-n40links-ap-pr_b2_s0_e20     # e-SNLI, 2,048 test pairs
python src/evaluation/step5_test.py rw rw1 rw2                                    # the original e-SNLI models
python src/core/td_lm.py test words_td_n40_s0                                     # TinyStories, 1,000 windows
python src/core/td_lm.py test ww:words_born-therm16p2_s0                          # the original TinyStories model
```

Each writes `results/step5_test_<tag>.json` or `results/td_lm_test_<tag>.json`, the files the tables and Figure 4
are made from. The tags of the four columns, three seeds each (`s0`, `s1`, `s2`):

| column | e-SNLI | TinyStories |
|---|---|---|
| TD-Born, noise-trained | `esnli_NativeBorn-n40links-ap-pr_b2_s*_e20` | `words_td_n40_s*` |
| two settings, noise-trained | `esnli_NativeBorn-n40both-ap-pr_b2_s*_e20` | `words_tdboth_n40_s*` |
| TD-Born, no noise | `esnli_NativeBorn-ap_b2_s*_e20` | `words_td_s*` |
| original model | `rw`, `rw1`, `rw2` (`esnli_Born-ap_b2_s*_e20`) | `ww:words_born-therm16p2_s*` |
| rotary positions (Secs. 4, 5) | `esnli_NativeBorn-n40links-ap-rope-pr_b2_s*_e20` | `words_tdrope_n40_s*` |

The readings are drawn with fixed seeds. On the laptop above, the seed-0 tests of the first row and of the original
model, on both tasks, were re-run from this repository's code and gave byte-identical files; another GPU may differ
in the last digits.

## Training

```bash
python src/core/train_phase.py --model NativeBorn-n40links-ap-pr --data esnli --blocks 2 --epochs 20 --seed 0 --tag esnli_NativeBorn-n40links-ap-pr_b2_s0_e20
python src/core/td_lm.py train words_td_n40_s0 --shots 40 --seed 0     # --both: two settings; --rope; no --shots: no noise
```

`train_phase.py` runs the e-SNLI Born Transformer's own trainer (`vendor/reading_why/train.py`) with the TD-Born
models registered; the model name says the training noise (`n40links`: 40 link readings, one setting; `n40both`: two
settings; `ap` alone: none; `-pr`: the readout read as word pairs in training too; `-rope`: rotary positions).
Training overwrites the saved run of the same tag.

## The checks of the paper

| | script | writes |
|---|---|---|
| exact evidence (Sec. 4) | `src/evaluation/step7_evidence.py <tag>` | `step7_evidence_<tag>.json` |
| equal total readings, the readout cut | `src/evaluation/step13_budget.py` | `step13_budget.json` |
| entanglement test, photons | `src/evaluation/step11_resource.py` | `step11_resource.json` |
| spread over draws | `src/evaluation/step11_draws.py` | `step11_draws.json` |
| softmax from one squeeze (Sec. 6, Fig. 8) | `src/evaluation/step9_euler.py` | `step9_euler.json` |
| stories (App. D) | `src/evaluation/td_story.py <tag> --n 1 --words 50 --shots 10` | printed (`td_story_appendix.log`) |
| products of one test pair (App. C) | `src/machine/step12_products.py` | `step12_products.npz` |
| ideal-lattice check (App. C) | `src/machine/step14_lattice.py` | `step14_lattice.json` |
| mqc3 cross-check (App. C) | `src/machine/step12_mqc3.py`, `step12_mqc3_dependence.py` | `step12_mqc3.json`, `step12_mqc3_dependence.npz` |

The draws of Strawberry Fields in `step12_mqc3.py` are not seeded, so each run differs within its statistical
spread. `step12_mqc3.json` and `step12_mqc3_set2.json` are the two runs the paper quotes (z of the means
−0.02 / 0.90 and −0.003 / 0.94, mean / sd); `step12_mqc3_set3.json` is a third run, made from this repository
(+0.03 / 1.04, variance ratio 0.99).

## The mqc3 cross-check

mqc3 1.0.0 is not on PyPI and needs NumPy 2.2, so it gets its own environment:

```bash
python -m venv .venv-mqc3 && . .venv-mqc3/bin/activate
pip install "git+https://github.com/HidehiroYonezawa/mqc3@8123dc30a52f48e9a27eacec03c091f6bed321b9" strawberryfields==0.23.0
python src/machine/step12_mqc3.py
```

Only its local simulator and its program classes are used; no account or server is needed.

## The figures

```bash
for f in src/figures/fig_*.py; do python "$f"; done          # into figures/
```

Each figure is drawn from `results/` (`fig_td_examples.py` and `fig_td_story.py` read the models live).
