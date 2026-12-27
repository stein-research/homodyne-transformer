"""Step 12, check (run in ~/venvs/mqc3): Do mqc3/SF shots or links depend on each other? 40 circuits x 10 links x 1000 shots, real products."""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import os; HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import math, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from mqc3.circuit import CircuitRepr
from mqc3.circuit.ops import intrinsic, std
from mqc3.circuit.state import BosonicState, GaussianState
from mqc3.client._local_simulator import local_run
d = np.load(HERE + "/results/step12_products.npz")
kind, pa, pb = d["kind"], d["a"], d["b"]
S, A = 0.5*10**-0.5, 0.5*10; V, C = (A+S)/2, (A-S)/2
rng = np.random.default_rng(3)
SH, NC = 1000, 40
pick = rng.choice(len(kind), NC*10, replace=False)
Z, AC, KIND, CIRC, M1 = [], [], [], [], []
t0 = time.time()
for ci in range(NC):
    idx = pick[ci*10:(ci+1)*10]
    c = CircuitRepr("links")
    for i, j in enumerate(idx):
        al, be = np.angle(pa[j]), -np.angle(pb[j])
        c.Q(2*i, 2*i+1) | std.BeamSplitter(math.pi/4, 0.0)
        c.Q(2*i) | intrinsic.Measurement(math.pi/2 - al)
        c.Q(2*i+1) | intrinsic.Measurement(math.pi/2 - be)
    for i in range(len(idx)):
        c.set_initial_state(2*i, BosonicState(np.array([1+0j]), [GaussianState(np.zeros(2, complex), np.diag([S, A]))]))
        c.set_initial_state(2*i+1, BosonicState(np.array([1+0j]), [GaussianState(np.zeros(2, complex), np.diag([A, S]))]))
    res = local_run(SH, "none", c).circuit_result
    vals = np.zeros((SH, 20))
    for s, shot in enumerate(res.measured_vals):
        for mv in shot: vals[s, mv.index] = mv.value
    for i, j in enumerate(idx):
        mag, o = abs(pa[j]*pb[j].conj()), (pa[j]*pb[j].conj()).real
        e = -mag/C*vals[:, 2*i]*vals[:, 2*i+1]
        law = (V/C)**2*mag**2 + o**2
        Z.append((e.mean()-o)/math.sqrt(law/SH)); KIND.append(kind[j]); CIRC.append(ci)
        x = (e-o)/math.sqrt(law); AC.append(np.mean(x[1:]*x[:-1]))
    M1.append(vals[:, 0::2] / math.sqrt(V))          # first outcomes of each link, standardised
    print(ci, round(time.time()-t0), flush=True)
Z, AC, KIND, CIRC = map(np.array, (Z, AC, KIND, CIRC))
print("z sd", Z.std().round(3), "mean", Z.mean().round(3), "n", len(Z))
for k in ("attention", "mlp", "readout"): print(" ", k, (KIND == k).sum(), Z[KIND == k].std().round(3))
cm = np.array([Z[CIRC == c].mean() for c in range(NC)])
print("sd of circuit means of z (expect 1/sqrt(10)=0.316 if independent):", cm.std().round(3))
print("lag-1 autocorr of shots: mean", np.mean(AC).round(4), "(expect 0, se", round(1/math.sqrt(SH*len(AC)),4), ")")
M = np.concatenate(M1); cc = np.corrcoef(M.T); off = cc[~np.eye(10, dtype=bool)]
print("cross-link corr of first outcomes in a shot: mean", off.mean().round(4), "max |.|", np.abs(off).max().round(4))
print("m1 var / v:", (M**2).mean().round(4))
np.savez(HERE + "/results/step12_mqc3_dependence.npz", Z=Z, KIND=KIND, CIRC=CIRC, AC=AC)
