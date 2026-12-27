"""Step 12b: mqc3 as a cross-check of the link law, on the products of a real e-SNLI test pair (step12_products.py).

A. The link in mqc3's own circuit model, run by its local simulator (Strawberry Fields, bosonic backend): two modes
   prepared with x and p variances (S, A) and (A, S) (S 5 dB below the vacuum, A 10 dB above; hbar = 1, vacuum 1/2),
   a 50:50 beam splitter (std.BeamSplitter(pi/4, 0)), and one homodyne each. mqc3 measures x sin(t) + p cos(t), so
   the quadrature x cos(alpha) + p sin(alpha) is t = pi/2 - alpha, with alpha = arg a on one mode and -arg b on the
   other. Each reading gives -|a||b|/c m m'. For sampled real products: the mean against Re(a conj b), the
   variance against the law, and the mean of 10 readings against link_shots (the paper's exact law), as
   standardised residuals and a two-sample Kolmogorov-Smirnov distance.
B. All products of the pair compiled into one lattice program (MachineryRepr, 101 macronodes a step), one
   reading each: a link is two adjacent macronodes, all four detectors of each at that mode's angle, feedforward
   zero, every macronode read out. Which outcomes of the lattice form a link, and with which covariance, is our
   assumption; mqc3 cannot run a lattice program locally. The angles are read back from the program and the
   products rebuilt from them. Serialised to protobuf; size, macronodes and time at 10 ns per macronode.

    ~/venvs/mqc3/bin/python step12_mqc3.py [--per-kind 100] [--shots 2000]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import math
import pathlib
import sys
import time

import numpy as np
from mqc3.circuit import CircuitRepr
from mqc3.circuit.ops import intrinsic, std
from mqc3.circuit.state import BosonicState, GaussianState
from mqc3.client._local_simulator import local_run
from mqc3.machinery import MachineryRepr
from mqc3.machinery.macronode_angle import MacronodeAngle
from mqc3.machinery.program import FFCoeffMatrixGenerationMethods as FF

HERE = pathlib.Path(__file__).resolve().parents[2]   # the repository
a_ = sys.argv[1:]
PER = int(a_[a_.index("--per-kind") + 1]) if "--per-kind" in a_ else 100
SHOTS = int(a_[a_.index("--shots") + 1]) if "--shots" in a_ else 2000
S, A = 0.5 * 10 ** -0.5, 0.5 * 10                       # as step4_const.py
V, C = (A + S) / 2, (A - S) / 2
LINKS_PER_CIRCUIT, N = 10, 10                            # 10 links a circuit (speed); 10 readings for the mean test
d = np.load(HERE / "results" / "step12_products.npz")
kind, pa, pb = d["kind"], d["a"], d["b"]
o_all = (pa * pb.conj()).real
out = dict(tag=str(d["tag"]), products={k: int((kind == k).sum()) for k in ("attention", "mlp", "readout")})
print(f"{d['tag']}: {len(kind)} products of one test pair", flush=True)


def link_shots(mag, o, n, rng):
    """The paper's exact law (native_model.py), in numpy."""
    chi = lambda: rng.gamma(n / 2, 2 / n, size=np.shape(o))
    return ((V * mag + C * o) * chi() - (V * mag - C * o) * chi()) / 2 / C


# ---- A. the link law in mqc3's circuit model --------------------------------------------------------------------
rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(np.flatnonzero(kind == k), PER, replace=False) for k in ("attention", "mlp", "readout")])
z_mean, var_ratio, std_sf, std_law, corr_dev = [], [], [], [], []
t0 = time.time()
for start in range(0, len(pick), LINKS_PER_CIRCUIT):
    idx = pick[start:start + LINKS_PER_CIRCUIT]
    c = CircuitRepr("links")
    for i, j in enumerate(idx):
        al, be = np.angle(pa[j]), -np.angle(pb[j])
        c.Q(2 * i, 2 * i + 1) | std.BeamSplitter(math.pi / 4, 0.0)
        c.Q(2 * i) | intrinsic.Measurement(math.pi / 2 - al)
        c.Q(2 * i + 1) | intrinsic.Measurement(math.pi / 2 - be)
    for i in range(len(idx)):
        c.set_initial_state(2 * i, BosonicState(np.array([1 + 0j]), [GaussianState(np.zeros(2, complex), np.diag([S, A]))]))
        c.set_initial_state(2 * i + 1, BosonicState(np.array([1 + 0j]), [GaussianState(np.zeros(2, complex), np.diag([A, S]))]))
    res = local_run(SHOTS, "none", c).circuit_result
    vals = np.zeros((SHOTS, 2 * len(idx)))
    for s, shot in enumerate(res.measured_vals):
        for mv in shot:
            vals[s, mv.index] = mv.value
    for i, j in enumerate(idx):
        m1, m2 = vals[:, 2 * i], vals[:, 2 * i + 1]
        mag, o = abs(pa[j] * pb[j].conj()), o_all[j]
        e = -mag / C * m1 * m2                                       # one reading
        law_var = ((V / C) ** 2 * mag ** 2 + o ** 2)                 # variance of one reading
        z_mean.append((e.mean() - o) / math.sqrt(law_var / SHOTS))
        var_ratio.append(e.var() / law_var)
        corr_dev.append(np.mean(m1 * m2) / (-C * math.cos(np.angle(pa[j]) - np.angle(pb[j]))))
        ten = e[: SHOTS // N * N].reshape(-1, N).mean(1)              # means of 10 readings
        std_sf.append((ten - o) / math.sqrt(law_var / N))
        std_law.append((link_shots(mag, np.full(len(ten), o), N, rng) - o) / math.sqrt(law_var / N))
    print(f"  {start + len(idx)}/{len(pick)} products ({time.time() - t0:.0f} s)", flush=True)
z_mean, var_ratio = np.array(z_mean), np.array(var_ratio)
sf_pool, law_pool = np.concatenate(std_sf), np.concatenate(std_law)


def ks(x, y):
    x, y = np.sort(x), np.sort(y)
    g = np.concatenate([x, y])
    return float(np.abs(np.searchsorted(x, g, "right") / len(x) - np.searchsorted(y, g, "right") / len(y)).max())


ksd = ks(sf_pool, law_pool)
ks_crit = 1.36 * math.sqrt(2 / len(sf_pool))                            # 5 % level
out["law_check"] = dict(products=len(pick), shots=SHOTS, links_per_circuit=LINKS_PER_CIRCUIT,
                        z_of_mean=dict(mean=float(z_mean.mean()), sd=float(z_mean.std()), frac_abs_gt_3=float((abs(z_mean) > 3).mean())),
                        variance_ratio=dict(median=float(np.median(var_ratio)), q05=float(np.quantile(var_ratio, .05)), q95=float(np.quantile(var_ratio, .95))),
                        covariance_ratio_median=float(np.median(corr_dev)),
                        ten_readings=dict(ks=ksd, ks_5pc=ks_crit, n=len(sf_pool),
                                          skew_sf=float(((sf_pool - sf_pool.mean()) ** 3).mean() / sf_pool.std() ** 3),
                                          skew_law=float(((law_pool - law_pool.mean()) ** 3).mean() / law_pool.std() ** 3)))
lc = out["law_check"]
print(f"A. {len(pick)} real products ({PER} each of attention, MLP, readout), {SHOTS} shots each in mqc3/Strawberry Fields:")
print(f"   mean vs Re(a conj b): z mean {lc['z_of_mean']['mean']:+.3f}, sd {lc['z_of_mean']['sd']:.3f}, |z|>3 {lc['z_of_mean']['frac_abs_gt_3']:.3f}")
print(f"   variance / law: median {lc['variance_ratio']['median']:.3f} (5-95 %: {lc['variance_ratio']['q05']:.3f}-{lc['variance_ratio']['q95']:.3f}); "
      f"<m m'> / (-c cos): median {lc['covariance_ratio_median']:.3f}")
print(f"   mean of 10 readings vs link_shots: KS {ksd:.4f} (5 % level {ks_crit:.4f}); skew {lc['ten_readings']['skew_sf']:.3f} vs {lc['ten_readings']['skew_law']:.3f}", flush=True)

# ---- B. the whole pair as one lattice program ---------------------------------------------------------------------
NL = 101
per_step = NL // 2                                                     # links a step (two macronodes each)
n_links = len(kind)
steps = math.ceil(n_links / per_step)
th = np.full(NL * steps, 0.0)
for j in range(n_links):
    s_, r_ = divmod(j, per_step)
    th[s_ * NL + 2 * r_] = math.pi / 2 - np.angle(pa[j])
    th[s_ * NL + 2 * r_ + 1] = math.pi / 2 + np.angle(pb[j])
t0 = time.time()
m = MachineryRepr(NL, steps, readout_macronode_indices=set(range(NL * steps)),
                  homodyne_angles=[MacronodeAngle(t, t, t, t) for t in th])
for lst in (m.ff_coeff_matrix_k_plus_1, m.ff_coeff_matrix_k_plus_n):
    lst.generation_methods = [FF.ZERO_FILLED] * len(lst)
back = np.array([m.get_homodyne_angle(i).theta_a for i in range(NL * steps)])
rebuilt = np.empty(n_links)
for j in range(n_links):
    s_, r_ = divmod(j, per_step)
    al, be = math.pi / 2 - back[s_ * NL + 2 * r_], math.pi / 2 - back[s_ * NL + 2 * r_ + 1]
    rebuilt[j] = abs(pa[j] * pb[j].conj()) * math.cos(al + be)
err = float(np.abs(rebuilt - o_all).max() / np.abs(o_all).max())
size = len(m.proto().SerializeToString())
out["program"] = dict(macronodes=NL * steps, steps=steps, links=n_links, bytes=size, rebuilt_rel_err=err,
                      time_one_reading_ms=NL * steps * 10e-9 * 1e3, time_ten_readings_ms=10 * NL * steps * 10e-9 * 1e3,
                      build_s=time.time() - t0)
pr = out["program"]
print(f"B. one lattice program for the pair, one reading per product: {n_links} links, {pr['macronodes']} macronodes "
      f"({steps} steps of {NL}), {size / 1e6:.1f} MB protobuf; products rebuilt from the program's angles: largest error "
      f"{err:.1e} of the largest product; at 10 ns per macronode {pr['time_one_reading_ms']:.2f} ms a reading, "
      f"{pr['time_ten_readings_ms']:.1f} ms for 10", flush=True)
json.dump(out, open(HERE / "results" / "step12_mqc3.json", "w"), indent=1)
