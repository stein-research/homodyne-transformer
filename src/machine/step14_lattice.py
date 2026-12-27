"""Step 14: the readout mapping on the ideal quad-rail lattice, from the sources to the products.

The platform paper's supplementary [Yokoyama et al., arXiv:2506.16147v2] gives every step used here:
  S1     four squeezed sources per time step k: A, C squeezed in p, B, D squeezed in x;
  S3-S4  two 50:50 beam splitters and the delays 1 and N give the distributed (computational) modes
         a_k = (A_k - B_k)/sqrt2, b_k = (A_{k-1} + B_{k-1})/sqrt2, c_k = (C_k - D_k)/sqrt2, d_k = (C_{k-N} + D_{k-N})/sqrt2,
         so (a, k) and (b, k+1) share the source pair (A_k, B_k), and (c, k) and (d, k+N) share (C_k, D_k);
  S5     the four-splitter B mixes a, b, c, d of macronode k into the measured modes A, B, C, D;
  S11    each detector reads m = x sin(theta) + p cos(theta);
  S34-35 with all four detectors of macronode k at one angle theta_k, B^-1 m_k = B^T m_k gives the outcomes of the
         distributed modes a, b, c, d at that angle.
Feedforward is off (zero), as in the mqc3 program of step12_mqc3.py.

The schedule is step12_mqc3.py's: 101 macronodes a step (N = 101), product j in step s at macronodes k = 101 s + 2 r
and k + 1 (r = 0..49, macronode 100 of a step idle), theta_k = pi/2 - arg a, theta_{k+1} = pi/2 + arg b. A reading is
m = r_a,k and m' = -r_b,k+1 (the sign is part of the mapping), so that <m m'> = -c cos(arg a - arg b), the paper's
link law, and the estimator is -|a||b|/c times the mean of m m'.

Every outcome is a linear map of the independent source quadratures, so the covariance of all outcomes is exact
(L diag(var) L^T). The script checks:
  1. the schedule: each macronode in at most one product, one angle per macronode, both ends in one step, no source
     pair used twice;
  2. the exact covariance of the reconstructed pair outcomes of whole steps of real products: variances v, pair
     covariances -c cos(arg a - arg b), and zero covariance between different products (also across steps and with
     the sources before the first macronode); the raw detector records, by contrast, are correlated across products;
  3. readings drawn end to end (source quadratures sampled and pushed through the lattice): the estimator's mean and
     variance against Eqs. (3)-(4), and the mean of 10 readings against the exact law (link_shots);
  4. a sensitivity, not a device model: a 1 % gain error on one detector, or a 0.01 rad angle error on one, breaks the
     exact cancellation; the size of the leak into the pair and into neighbours is reported.
Not checked here: loss, detector noise, source mismatch over time, temporal correlations, finite measurement windows,
the order and labels of mqc3's outcomes, or any hardware.

    ~/venvs/qml/bin/python step14_lattice.py [--steps 6] [--shots 4000]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[2]   # the repository
a_ = sys.argv[1:]
STEPS = int(a_[a_.index("--steps") + 1]) if "--steps" in a_ else 6
SHOTS = int(a_[a_.index("--shots") + 1]) if "--shots" in a_ else 4000
S, A = 0.5 * 10 ** -0.5, 0.5 * 10                      # as step4_const.py: 5 dB below, 10 dB above the vacuum 1/2
V, C = (A + S) / 2, (A - S) / 2
N = NL = 101
BS = 0.5 * np.array([[1, 1, -1, -1], [-1, 1, 1, -1], [1, 1, 1, 1], [-1, 1, -1, 1]])   # S5
assert np.allclose(BS @ BS.T, np.eye(4))

d = np.load(HERE / "results" / "step12_products.npz")
kind, pa, pb = d["kind"], d["a"], d["b"]
n_all = len(kind)

# ---- 1. the schedule ----------------------------------------------------------------------------------------------
per_step = NL // 2
steps_all = math.ceil(n_all / per_step)
K_all = steps_all * NL
owner = np.full(K_all, -1)
theta_all = np.zeros(K_all)
ends = np.zeros((n_all, 2), int)
for j in range(n_all):
    s_, r_ = divmod(j, per_step)
    k = s_ * NL + 2 * r_
    ends[j] = k, k + 1
    for kk, t in ((k, math.pi / 2 - np.angle(pa[j])), (k + 1, math.pi / 2 + np.angle(pb[j]))):
        assert owner[kk] == -1, "macronode used twice"
        owner[kk], theta_all[kk] = j, t
assert (ends[:, 1] // NL == ends[:, 0] // NL).all(), "a product crosses a step"
assert len(set(ends[:, 0])) == n_all, "a source pair (A_k, B_k) used twice"       # product j uses the pair of k = ends[j, 0]
sched = dict(products=n_all, macronodes=K_all, steps=steps_all, idle=int((owner == -1).sum()),
             macronodes_per_product=K_all / n_all, time_one_reading_ms=K_all * 10e-9 * 1e3)
print(f"1. schedule: {n_all} products on {K_all} macronodes ({steps_all} steps of {NL}), each macronode in at most one "
      f"product, one angle each, both ends in one step, each source pair once; {sched['idle']} idle; "
      f"{sched['time_one_reading_ms']:.2f} ms a reading at 10 ns a macronode")


# ---- the lattice as a linear map of the sources -------------------------------------------------------------------
def lattice(theta, gain=None, dtheta=None):
    """Rows: raw outcomes M (K x 4, detector order A, B, C, D); columns: source quadratures. Sources run from
    t = -N to K-1 (those before 0 feed the first macronodes' b and d). Returns (M, var of each source column)."""
    K = len(theta)
    T0 = -N
    nt = K - T0
    col = lambda lab, t, q: ((t - T0) * 4 + "ABCD".index(lab)) * 2 + q          # q: 0 = x, 1 = p
    var = np.empty(nt * 8)
    for t in range(T0, K):
        for lab in "ABCD":
            sq_p = lab in "AC"                                                     # S1: A, C squeezed in p
            var[col(lab, t, 0)] = A if sq_p else S
            var[col(lab, t, 1)] = S if sq_p else A
    r2 = 2 ** -0.5
    M = np.zeros((K, 4, nt * 8))
    for k in range(K):
        for q in (0, 1):
            dist = np.zeros((4, nt * 8))                                           # S4: a, b, c, d of macronode k
            dist[0, col("A", k, q)], dist[0, col("B", k, q)] = r2, -r2
            dist[1, col("A", k - 1, q)], dist[1, col("B", k - 1, q)] = r2, r2
            dist[2, col("C", k, q)], dist[2, col("D", k, q)] = r2, -r2
            dist[3, col("C", k - N, q)], dist[3, col("D", k - N, q)] = r2, r2
            meas = BS @ dist                                                       # S5: measured modes A, B, C, D
            for i in range(4):
                th = theta[k] + (0 if dtheta is None else dtheta[k, i])
                M[k, i] += (math.sin(th) if q == 0 else math.cos(th)) * meas[i]   # S11
    if gain is not None:
        M *= gain[:, :, None]
    return M, var


def pairs(M, js, k0):
    """Reconstructed outcomes r = B^T M (S35) and the product rows m = r_a,k, m' = -r_b,k+1."""
    R = np.einsum("ji,kjc->kic", BS, M)                                            # B^-1 = B^T
    m = np.stack([R[ends[j, 0] - k0, 0] for j in js])
    mp = np.stack([-R[ends[j, 1] - k0, 1] for j in js])
    return m, mp


def cov(X, Y, var):
    return (X * var) @ Y.T


# ---- 2. exact covariance over whole steps -------------------------------------------------------------------------
rng = np.random.default_rng(0)
out = dict(schedule=sched, S=S, A=A, c=C, v=V, N=N)
first = list(range(0, STEPS))                                                      # the first steps, and a block later on
later = list(range(steps_all // 2, steps_all // 2 + STEPS))
res2 = {}
for name, blk in (("first", first), ("middle", later)):
    k0 = blk[0] * NL
    theta = theta_all[k0:(blk[-1] + 1) * NL]
    M, var = lattice(theta)
    js = [j for j in range(n_all) if blk[0] <= ends[j, 0] // NL <= blk[-1]]
    m, mp = pairs(M, js, k0)
    Z = np.concatenate([m, mp])
    Cz = cov(Z, Z, var)
    nj = len(js)
    want = -C * np.cos(np.angle(pa[js]) - np.angle(pb[js]))
    err_var = np.abs(np.diag(Cz) - V).max()
    err_pair = np.abs(np.diag(Cz[:nj, nj:]) - want).max()
    off = Cz.copy()
    off[np.arange(2 * nj), np.arange(2 * nj)] = 0
    off[np.arange(nj), nj + np.arange(nj)] = 0
    off[nj + np.arange(nj), np.arange(nj)] = 0
    err_cross = np.abs(off).max()
    Mr = M.reshape(len(theta) * 4, -1)
    Cm = cov(Mr, Mr, var)
    sd = np.sqrt(np.diag(Cm))
    corr = Cm / np.outer(sd, sd)
    own = np.repeat(np.arange(len(theta)), 4)
    same = owner[k0 + own][:, None] == owner[k0 + own][None, :]
    raw_cross = np.abs(np.where(same, 0, corr)).max()
    res2[name] = dict(steps=[blk[0], blk[-1]], products=nj, max_err_variance=float(err_var), max_err_pair_cov=float(err_pair),
                      max_abs_cross_cov=float(err_cross), raw_records_max_abs_corr_across_products=float(raw_cross))
    print(f"2. exact covariance, steps {blk[0]}-{blk[-1]} ({nj} products): |Var - v| <= {err_var:.1e}, "
          f"|Cov(m,m') + c cos| <= {err_pair:.1e}, |Cov| between products <= {err_cross:.1e}; "
          f"raw detector records of different products: |corr| up to {raw_cross:.2f}")
out["exact_covariance"] = res2

# ---- 3. readings drawn end to end ---------------------------------------------------------------------------------
k0 = 0
theta = theta_all[:STEPS * NL]
M, var = lattice(theta)
js = [j for j in range(n_all) if ends[j, 0] < STEPS * NL]
m, mp = pairs(M, js, k0)
L = np.concatenate([m, mp])                                                        # rows: outcomes, cols: sources
mag = np.abs(pa[js]) * np.abs(pb[js])
o = (pa[js] * pb[js].conj()).real
cosd = np.cos(np.angle(pa[js]) - np.angle(pb[js]))
nj = len(js)
est = np.zeros((SHOTS, nj))
for s0 in range(0, SHOTS, 500):
    src = rng.standard_normal((min(500, SHOTS - s0), len(var))) * np.sqrt(var)     # the sources, one row a shot
    out_ = src @ L.T
    est[s0:s0 + len(src)] = -mag / C * out_[:, :nj] * out_[:, nj:]
z = (est.mean(0) - o) / np.sqrt(mag ** 2 * (V ** 2 / C ** 2 + cosd ** 2) / SHOTS)
vr = est.var(0) / (mag ** 2 * (V ** 2 / C ** 2 + cosd ** 2))
zs = (est - est.mean(0)) / est.std(0)                                             # each product standardised
c_lag = float((zs[:-1] * zs[1:]).mean())                                           # shot r with shot r+1
c_nb = float((zs[:, :-1] * zs[:, 1:]).mean())                                      # product j with product j+1


def link_shots(mag_, o_, n, rng_):
    chi = lambda: rng_.gamma(n / 2, 2 / n, size=np.shape(o_))
    return ((V * mag_ + C * o_) * chi() - (V * mag_ - C * o_) * chi()) / 2 / C


ten = est[: SHOTS // 10 * 10].reshape(SHOTS // 10, 10, nj).mean(1)
ten_z = ((ten - o) / mag).ravel()
law = ((link_shots(np.tile(mag, (SHOTS // 10, 1)), np.tile(o, (SHOTS // 10, 1)), 10, rng) - o) / mag).ravel()
xs = np.sort(np.concatenate([ten_z, law]))
ksd = float(np.abs(np.searchsorted(np.sort(ten_z), xs, "right") / len(ten_z)
                   - np.searchsorted(np.sort(law), xs, "right") / len(law)).max())
ks5 = 1.358 * math.sqrt(2 / len(ten_z))
out["end_to_end"] = dict(products=nj, shots=SHOTS, z_mean=float(z.mean()), z_sd=float(z.std()),
                         z_abs_gt3=int((np.abs(z) > 3).sum()), var_ratio_median=float(np.median(vr)),
                         var_ratio_q05=float(np.quantile(vr, .05)), var_ratio_q95=float(np.quantile(vr, .95)),
                         corr_between_shots=float(c_lag), corr_between_products=float(c_nb), ks_ten=ksd, ks_5pc=ks5)
print(f"3. end to end, {nj} products x {SHOTS} shots from the sources: z of the mean {z.mean():+.3f} (sd {z.std():.3f}, "
      f"{(np.abs(z) > 3).sum()} beyond 3); variance / Eq. (4) median {np.median(vr):.3f} "
      f"({np.quantile(vr, .05):.3f}-{np.quantile(vr, .95):.3f}); corr between shots {c_lag:+.4f}, between products "
      f"{c_nb:+.4f}; mean of 10 readings vs exact law: KS {ksd:.4f} (5 % level {ks5:.4f})")

# ---- 4. sensitivity: one detector off -----------------------------------------------------------------------------
k0 = 0
theta = theta_all[:2 * NL]
js = [j for j in range(n_all) if ends[j, 0] < 2 * NL]
nj = len(js)
want = -C * np.cos(np.angle(pa[js]) - np.angle(pb[js]))
sens = {}
for label, kw in (("gain_1pc_detector_B", dict(gain=np.where(np.arange(4) == 1, 1.01, 1.0) * np.ones((len(theta), 4)))),
                  ("angle_0.01rad_detector_B", dict(dtheta=np.where(np.arange(4) == 1, 0.01, 0.0) * np.ones((len(theta), 4))))):
    M, var = lattice(theta, **kw)
    m, mp = pairs(M, js, k0)
    Z = np.concatenate([m, mp])
    Cz = cov(Z, Z, var)
    pair_bias = np.abs(np.diag(Cz[:nj, nj:]) - want).max() / C
    off = Cz.copy()
    off[np.arange(2 * nj), np.arange(2 * nj)] = 0
    off[np.arange(nj), nj + np.arange(nj)] = 0
    off[nj + np.arange(nj), np.arange(nj)] = 0
    sens[label] = dict(max_pair_cov_error_over_c=float(pair_bias), max_cross_cov_over_c=float(np.abs(off).max() / C))
    print(f"4. {label} on every macronode: pair covariance off by up to {pair_bias:.1e} c; covariance with other "
          f"products up to {np.abs(off).max() / C:.1e} c")
out["sensitivity"] = sens
json.dump(out, open(HERE / "results" / "step14_lattice.json", "w"), indent=1)
