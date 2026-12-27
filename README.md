# Homodyne Correlations as Transformer Products on a Time-Domain Cluster State

Companion to the paper by Teerawat Tongloy<sup>1</sup>, Jiraporn Pongsopa<sup>2</sup> and Rangsan Jomtarak<sup>2</sup>.

<sup>1</sup> School of Integrated Innovative Technology, King Mongkut's Institute of Technology Ladkrabang (KMITL), Bangkok, Thailand<br>
<sup>2</sup> Faculty of Science and Technology, Suan Dusit University, Bangkok, Thailand

| | |
|---|---|
| Try it: a sentence pair read from simulated light, one link drawn from the light, a story written from 10 readings (CPU is enough, no install) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stein-research/homodyne-transformer/blob/main/demo/demo.ipynb) |
| Train the model on e-SNLI with the links' noise, then read the test set from light (GPU; downloads the data) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stein-research/homodyne-transformer/blob/main/demo/train.ipynb) |
| Run it on your own computer, and reproduce the paper's tables, figures and checks | [docs/run-locally.md](docs/run-locally.md) |
| Paper (preprint) | to be added |
| Code archive | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25696062.svg)](https://doi.org/10.5281/zenodo.25696062) (all versions) |
| Builds on | Writing Why, [doi:10.5281/zenodo.25572029](https://doi.org/10.5281/zenodo.25572029) ([code](https://github.com/stein-research/writing-why)) |

![The TD-Born Transformer and the time-domain machine that reads its products](figures/native_arch.png)

*The TD-Born Transformer (left) and the time-domain machine (right, schematic). Every product of the attention, the
MLP and the readout (marked by a detector) is read from one entangled link of the cluster state; the rest is on the
computer. Everything is simulated here.*

A time-domain optical machine builds a large entangled cluster state of light, one 10 ns time bin after another,
and computes by choosing the angle at which each bin is measured. This repository asks which parts of a transformer
such a machine can read directly, and answers with the **TD-Born Transformer**: a Born-rule transformer whose
products are all read from homodyne correlations of the cluster state's links, with a single detector setting for
attention. Trained with the links' own noise, it keeps 75.3 % on e-SNLI and 42.2 % on TinyStories at 10 readings per
product, against 72.4 % and 27.2 % for the earlier Born-rule models trained without it.

## How it works

![The cluster state as a cylinder of time bins](figures/cylinder.png)

*The machine's light is one string of 10 ns time bins: a short delay links each bin to the next, a long delay to the
bin N later, so wound N bins to a turn it is a lattice rolled into a cylinder that grows along time. One linked pair, read at the angles arg a and −arg b, gives one product Re(a b*).*

**One link, one product.** Two neighbouring bins of the cluster state form a link. Read by homodyne at the angles
$\alpha = \arg a$ and $\beta = -\arg b$, its two outcomes satisfy

```math
\langle m\,m'\rangle = -c\,\cos(\arg a-\arg b), \qquad
\mathrm{Re}(a\bar b) \approx -\frac{|a|\,|b|}{c}\,\frac1n\sum_{k=1}^{n} m_k\,m'_k ,
```

with $c$ the link's known strength. The data enter only as detector angles: no gate and no feedforward. The computer
multiplies the magnitudes back. The demo draws the link from the light itself (two squeezed modes on a beam
splitter) and checks the law:

![The link law: the mean product of the two outcomes against the angle, and the outcomes at three angles](docs/link_law.png)

**Every product of the transformer is one such reading.**

```math
w_{ij} = \frac{\big(\mathrm{Re}\langle q_i|k_j\rangle\big)^2}{\sum_{j'}\big(\mathrm{Re}\langle q_i|k_{j'}\rangle\big)^2}
\qquad\text{(attention)}
```

```math
\mathrm{Re}\big[(W_1h)_d\,\overline{(W_2h)_d}\big] \qquad\text{(MLP)}
```

```math
P_g \propto \sum_{b\in g}\Big|\sum_t x_{tb}\Big|^2 = \sum_{b\in g}\Big(\sum_t |x_{tb}|^2 + 2\sum_{t\lt u}\mathrm{Re}\big(x_{tb}\,\overline{x_{ub}}\big)\Big)
\qquad\text{(readout)}
```

- **Attention** reads only the real part of each overlap: one detector setting instead of two.
- **The readout** is read between words, $\mathrm{Re}(x_t\bar x_u)$ for $t \lt u$, so the two angles really differ.
- **The computer** squares, sums, normalises and applies the matrices; with the denominators held, the noiseless model
  keeps exact word evidence on e-SNLI.
- **Training with the links' noise** uses the exact law of the mean of $n$ readings (a difference of two $\chi^2$
  variables), so the model learns to live with few readings.

One e-SNLI test pair needs 102,660 products: one reading of each is 2,054 steps of 101 time bins, 2.07 ms at 10 ns a
bin (Appendix C of the paper, cross-checked with the mqc3 programming library).

## What the paper finds

![Accuracy against readings per product, e-SNLI and TinyStories](figures/results.png)

*Test accuracy against readings per product, three training seeds each (bars: their range), every product read from
simulated links. Right of each panel: the models without link noise.*

| readings per product | TD-Born, noise-trained | two settings, noise-trained | TD-Born, no noise | original model |
|---|---|---|---|---|
| **e-SNLI**, 10 | **75.3 (0.7)** | 76.1 (0.5) | 72.8 (1.2) | 72.4 (0.7) |
| e-SNLI, 100 | 77.1 (0.5) | 78.2 (0.7) | 76.4 (1.0) | 77.4 (0.5) |
| e-SNLI, noiseless | 77.3 (0.2) | 78.8 (0.5) | 77.4 (1.2) | 77.8 (0.5) |
| **TinyStories**, 10 | **42.2 (0.1)** | 42.4 (0.3) | 27.9 (1.1) | 27.2 (0.2) |
| TinyStories, 100 | 47.4 (0.2) | 47.6 (0.3) | 46.4 (1.1) | 46.4 (0.2) |
| TinyStories, noiseless | 47.9 (0.2) | 48.1 (0.2) | 49.0 (0.7) | 49.1 (0.1) |

*Test accuracy (%), mean (sd) of three seeds: e-SNLI on 2,048 test pairs; TinyStories next word over 8,192 words on
1,000 test windows (its readout on the computer). The original models are the e-SNLI Born Transformer and the
TinyStories model of Writing Why, trained without link noise.*

- **Few readings.** Training with the links' noise is what makes 10 readings enough; noiseless, the TD-Born
  Transformer is within about one point of the original models.
- **One setting.** Reading only the real part of the attention overlaps costs 0.2 to 1.5 points against two
  settings, and halves the attention products.
- **Softmax from one squeeze.** The $n$-pass readout of Writing Why tends to a softmax; on this machine one squeezing
  gate per word, $r_w = g\,\mathrm{Re}\,\psi_w$, gives it at once, because squeezing composes:

```math
\frac{\mathrm{Var}_w}{\sum_v \mathrm{Var}_v} = \frac{e^{2r_w}}{\sum_v e^{2r_v}} = \frac{e^{2g\,\mathrm{Re}\,\psi_w}}{\sum_v e^{2g\,\mathrm{Re}\,\psi_v}} .
```

![n passes of light against one squeeze per word](figures/squeeze.png)

*(a) The n-pass readout; (b) one squeezing gate per word, its angle setting the variance gain; (c, d) distance to the
softmax against the number of passes, and against the largest squeezing allowed, with angle errors (simulated, on
100 test windows of Writing Why's softmax-limit model).*

**What is not claimed.** Everything is simulated. In the ideal lattice, the platform's published readout equations
([arXiv:2506.16147](https://arxiv.org/abs/2506.16147)) give outcomes of linked modes with this law, which the paper
checks from the squeezed sources to the products; the deployed interface, calibration and schedule remain to be
confirmed with the hardware. The operations are Gaussian and no quantum advantage is claimed: unentangled light with
more photons gives the same readings.

## Contents

| | |
|---|---|
| [`demo/`](demo/) | the two notebooks and their engine, [`homodyne.py`](demo/homodyne.py) |
| [`src/core/`](src/core/) | the TD-Born Transformer (`native_model.py` for e-SNLI, `td_lm.py` for TinyStories), the link law and its noise, the trainer |
| [`src/evaluation/`](src/evaluation/) | the tests read from light (Tables 2 and 3), the evidence, the equal-budget and entanglement checks, the squeeze, the stories |
| [`src/machine/`](src/machine/) | the products of one test pair, the mqc3 cross-check of the link law and the lattice program, the ideal-lattice check |
| [`src/figures/`](src/figures/) | the scripts that draw the paper's figures, into [`figures/`](figures/) |
| [`vendor/`](vendor/) | the code of the earlier models this one builds on, from their public releases (MIT, same authors), unchanged but for import paths; see [`vendor/README.md`](vendor/README.md) |
| [`results/`](results/) | the trained models (three seeds of each), the earlier models compared against, every test and check the paper quotes, and the e-SNLI and TinyStories vocabularies |
| [`data/`](data/) | where e-SNLI and TinyStories go (downloaded and checked, not stored) |
| [`docs/`](docs/) | [running it locally and reproducing the paper](docs/run-locally.md); the figures of this page |

## Acknowledgements

We thank the authors of e-SNLI and TinyStories for releasing their data, and the developers of mqc3 for releasing it
as open source.

## Use of AI tools

An AI assistant (Claude, Anthropic) was used under the authors' direction to write and run simulation and analysis
code, to write the code that draws the figures, to check the platform's published equations, to search the
literature and check the references against their sources, and to draft and revise the text. A second AI assistant
(ChatGPT, OpenAI) was used to review drafts, to check the lattice mapping and the derivations against the platform's
equations, and to suggest revisions; each suggestion was checked before use. The authors chose what to cite, retained
responsibility for the study design, the scientific judgments and the claims, checked the reported results against
the saved data and the code, and take full responsibility for the content.

## Licence and citation

Code: MIT ([`LICENSE`](LICENSE)). e-SNLI: MIT, its SNLI sentences CC BY-SA 4.0; TinyStories: CDLA-Sharing-1.0; the
vocabularies derived from them keep those licences (see [`data/README.md`](data/README.md)). Please cite the paper
([`CITATION.cff`](CITATION.cff)); the code is archived at Zenodo, [doi:10.5281/zenodo.25696062](https://doi.org/10.5281/zenodo.25696062).

## Contact

Teerawat Tongloy, teerawat.to@kmitl.ac.th
