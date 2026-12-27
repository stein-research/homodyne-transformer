"""Step 9: a softmax readout native to time-domain light. Squeezing composes, S(r/n)^n = S(r), so one gate already gives
the exponential: the anti-squeezed quadrature's variance is e^{2r} v0. Set r_v = g Re psi_v per word (shifted, so
r >= 0) and the normalised variances e^{2 r_v} are softmax's weights e^{2 g Re psi_v}; Writing Why needs n passes for its
(1 + g psi / n)^{2n} to approach that limit. What costs here is the machine, not n:
  - each teleportation step adds variance delta = 10^{-dB/10} (5 dB resource: 0.316, step 6) AFTER its gate, so a
    squeeze split over n steps (if one gate cannot squeeze enough) accumulates delta sum_k e^{2 r k / n}, which
    depends on r: it distorts the weights unless subtracted (the computer knows r, n and delta);
  - a cap of D dB on the squeeze cuts the softmax: words more than D dB below the top are not read (weight 0);
  - an angle error of sigma rad on each word's gate: the gain cot^2 t is steepest where the squeeze is strongest;
  - N homodyne shots per word estimate a variance with relative error sqrt(2 / N) (chi^2 law).
Evaluated on Writing Why's model trained at the softmax limit (words_born-softlimit_s0, test 0.4908), whose readout
is exactly exp(2 g Re psi): no retraining. Also the n-pass readout |1 + g psi / n|^{2n} on the same psi, for the
ablation against Writing Why's passes. Only a model of the gates: no quantum advantage, and r is a number the
computer already has (it sets the gate), as every angle in TD-Born.

    python step9_euler.py [--windows 100]          # writes results/step9_euler.json
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import argparse
import json
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

import paths  # noqa: E402
paths.use("writing")
HERE = paths.ROOT
import models as lm  # noqa: E402
import tasks  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--windows", type=int, default=100)
p.add_argument("--tag", default="words_born-softlimit_s0")
a = p.parse_args()
torch.set_num_threads(4)
BODY = HERE / "results"
run = json.load(open(BODY / f"{a.tag}.json"))
d = tasks.get("tinywords", n_train=1)
x, y = torch.tensor(d["x_test"][:a.windows]), torch.tensor(d["y_test"][:a.windows])
m = lm.build(run["model"], 8192, 128).double().eval()
m.load_state_dict(torch.load(BODY / f"{a.tag}.pt", map_location="cpu"))
assert m.pair_mix == 1 and m.softlimit
g = torch.exp(m.log_gain).item()
V0 = 0.5


def psi_of(ids):
    with torch.no_grad():
        h, _ = m.hidden(ids, m.amplitudes(ids))
        u = h / (h ** 2).sum(-1, keepdim=True).sqrt().clamp(min=1e-30)
        A, B = m.registers(u)
        return torch.einsum("blki,blkj->blij", A, B).flatten(-2)                  # [b, L, V] complex


def squeeze(logit, D=math.inf, n=1, dB=5.0, N=0, subtract=False, sigma=0.0):
    """Weights from variances: 2 r = logit - (top - D ln10 / 10), cut at 0; n steps, each adding delta after its
    gate; N shots (0: the mean itself). Returns log weights."""
    two_r = (logit - logit.amax(-1, keepdim=True) + D * math.log(10) / 10).clamp(min=0) if math.isfinite(D) else \
        logit - logit.amax(-1, keepdim=True) + 60.0                               # uncapped: shift only (no floor)
    delta = 10 ** (-dB / 10)
    step = two_r / n
    unread = two_r <= 0                                                            # below the cap: never measured
    if sigma:                         # one macronode, angles (-t, t, -t, t): variance gain cot^2 t; t off by sigma (rad)
        t = torch.atan(torch.exp(-two_r / 2)) + sigma * torch.randn_like(two_r)
        two_r = torch.log(1 / torch.tan(t.abs().clamp(min=1e-9)) ** 2)
    var = V0 * torch.exp(two_r)
    off = torch.zeros_like(var)
    if delta:
        for k in range(n):                                                         # noise of step k, amplified after
            off = off + delta * torch.exp(step * (n - 1 - k))
    est = var + off
    if N:
        est = est * torch._standard_gamma(torch.full_like(est, N / 2)) * 2 / N
    if subtract:
        est = (est - off).clamp(min=1e-300)
    lw = torch.log(est)
    return lw.masked_fill(unread, -math.inf) if math.isfinite(D) else lw   # below the cap: not read, weight 0


def npass(psi, n):
    return n * torch.log((1 + g * psi / n).abs() ** 2)


cases = {"exact softmax": lambda s, lg: lg}
for n in (1, 2, 4, 8, 16, 64):
    cases[f"n-pass {n}"] = (lambda n: lambda s, lg: npass(s, n))(n)
for D in (5, 10, 15, 20, 30, 40):
    cases[f"squeeze cap {D} dB"] = (lambda D: lambda s, lg: squeeze(lg, D=D, dB=math.inf))(D)
for N in (10, 100, 1000, 10000):
    cases[f"squeeze 20 dB, {N} shots"] = (lambda N: lambda s, lg: squeeze(lg, D=20, N=N))(N)
for n in (1, 4, 16):
    cases[f"squeeze 20 dB, {n} steps"] = (lambda n: lambda s, lg: squeeze(lg, D=20, n=n))(n)
    cases[f"squeeze 20 dB, {n} steps, subtracted"] = (lambda n: lambda s, lg: squeeze(lg, D=20, n=n, subtract=True))(n)
for n in (1, 4, 16):
    cases[f"squeeze 20 dB, {n} steps, 1000 shots, subtracted"] = (lambda n: lambda s, lg: squeeze(lg, D=20, n=n, N=1000, subtract=True))(n)

for D in (10, 20, 30, 40):
    for sg in (1e-3, 3e-3, 1e-2):
        cases[f"squeeze {D} dB, angle error {sg * 1e3:g} mrad"] = (lambda D, sg: lambda s, lg: squeeze(lg, D=D, subtract=True, sigma=sg))(D, sg)
        cases[f"squeeze {D} dB, angle error {sg * 1e3:g} mrad, 1000 shots"] = (lambda D, sg: lambda s, lg: squeeze(lg, D=D, N=1000, subtract=True, sigma=sg))(D, sg)
tot = {k: [0, 0.0, 0.0, 0] for k in cases}                                         # hits, nll, tv, covered
count = 0
torch.manual_seed(0)
for i in range(0, len(x), 4):
    ids, yy = x[i:i + 4], y[i:i + 4]
    s = psi_of(ids)
    lg = 2 * g * s.real
    keep = yy != -100
    pe = torch.softmax(lg, -1)
    for k, f in cases.items():
        lp = torch.log_softmax(f(s, lg), -1)
        tot[k][0] += (lp.argmax(-1)[keep] == yy[keep]).sum().item()
        lt = lp.gather(-1, yy.clamp(min=0)[..., None])[..., 0]
        cov = keep & torch.isfinite(lt)
        tot[k][1] += -lt[cov].sum().item()
        tot[k][3] += cov.sum().item()
        tot[k][2] += 0.5 * (lp.exp() - pe).abs().sum(-1)[keep].sum().item()
    count += keep.sum().item()
out = dict(tag=a.tag, windows=a.windows, positions=count, gain=g, rows={})
print(f"{a.tag}: {a.windows} windows, {count} positions, g = {g:.2f}, logits' spread below", flush=True)
for k, (h, nll, tv, c) in tot.items():
    out["rows"][k] = dict(accuracy=h / count, covered=c / count, ppl_covered=math.exp(nll / c), tv_to_softmax=tv / count)
    print(f"  {k:48s} acc {h / count:.4f}  target read {c / count:.3f}  ppl there {math.exp(nll / c):7.3f}  "
          f"TV to softmax {tv / count:.3f}", flush=True)
s = psi_of(x[:4])
lg = 2 * g * s.real
gap = (lg.amax(-1, keepdim=True) - lg)
for q in (0.5, 0.99, 0.999):
    print(f"  dB below the top word, quantile over words {q}: {10 / math.log(10) * gap.quantile(q, dim=-1).median().item():.1f} "
          f"(median over positions)")
pt = torch.softmax(lg, -1)
top_mass = [(pt * (gap * 10 / math.log(10) < D)).sum(-1).median().item() for D in (5, 10, 20, 40)]
out["mass_within_dB"] = dict(zip(("5", "10", "20", "40"), top_mass))
print("  softmax mass within 5/10/20/40 dB of the top (median):", [round(v, 3) for v in top_mass])
json.dump(out, open(HERE / "results" / "step9_euler.json", "w"), indent=1)
