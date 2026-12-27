"""Step 12a: every product a real e-SNLI test pair sends to the light, from TD-Born (noise-trained, seed 0), with
the readout read as word pairs. Writes results/step12_products.npz: kind (attention, mlp, readout), a, b (complex),
for Re(a conj b), the products read from links (padded positions excluded), and the model's noiseless output.

    ~/venvs/qml/bin/python step12_products.py [TAG] [--pair 0]
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import sys

import numpy as np
import torch

import native_model
from load_phase import HERE, load

a = sys.argv[1:]
tag = next((t for t in a if not t.startswith("--") and not t.isdigit()), "esnli_NativeBorn-n40links-ap-pr_b2_s0_e20")
k = int(a[a.index("--pair") + 1]) if "--pair" in a else 0
m, d, _ = load(tag)
m = m.eval()
ids = torch.tensor(d["x_test"][k:k + 1])
words = [d["words"][i] for i in d["x_test"][k] if i]
with torch.no_grad():
    p0 = m(ids)
    native_model.RECORD = []
    m.noise_in_eval = True
    m.noise = dict(shots=10, gain=None, simulate=True, readout="pairs")
    m(ids)
rec, native_model.RECORD = native_model.RECORD, None
kind = np.concatenate([np.full(len(x), name) for name, x, _ in rec])
A = np.concatenate([x.numpy() for _, x, _ in rec]).astype(np.complex128)
B = np.concatenate([y.numpy() for _, _, y in rec]).astype(np.complex128)
np.savez(HERE / "results" / "step12_products.npz", kind=kind, a=A, b=B, p0=p0.numpy(), y=d["y_test"][k], words=np.array(words), tag=tag)
print(f"{tag}, test pair {k} ({len(words)} tokens): " + " ".join(words))
print("noiseless P", np.round(p0.numpy()[0], 4), "label", d["y_test"][k])
for name in ("attention", "mlp", "readout"):
    print(f"  {name}: {int((kind == name).sum())} products")
print(f"  all: {len(kind)} products")
