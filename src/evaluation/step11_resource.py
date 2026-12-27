"""Does the reading need entanglement? The n-reading law (Eq. link) depends on the resource only through c/v.
Test TD-Born (noise-trained, e-SNLI) with three resources, every product read from simulated links:
  entangled   S 5 dB below vacuum, A 10 dB above (the paper's resource)
  separable   S at the vacuum, A 10 dB above: not entangled, lower c/v
  separable   S at the vacuum, A 15 dB above: not entangled, the same c/v as the entangled resource
Also the mean photon number per bin, (v/vac - 1)/2 with vac = 1/2.

    python step11_resource.py [TAG] [--n 2048]      # writes results/step11_resource.json
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import sys

import torch

import native_model
from load_phase import HERE, load

a = sys.argv[1:]
tag = next((t for t in a if not t.startswith("--") and not t.isdigit()), "esnli_NativeBorn-n40links-ap-pr_b2_s0_e20")
n_test = int(a[a.index("--n") + 1]) if "--n" in a else 2048
torch.set_num_threads(4)
VAC = 0.5
RES = {"entangled, 5 dB / 10 dB": (10 ** -0.5, 10.0), "separable, 0 dB / 10 dB": (1.0, 10.0),
       "separable, 0 dB / 15 dB": (1.0, 10 ** 1.5)}
m, d, _ = load(tag)
m = m.float().eval()
ids, y = torch.tensor(d["x_test"][:n_test]), torch.tensor(d["y_test"][:n_test])
out = dict(tag=tag, n=n_test, rows=[])
with torch.no_grad():
    for name, (s, A) in RES.items():
        native_model.LINK_V, native_model.LINK_C = VAC * (A + s) / 2, VAC * (A - s) / 2
        v, c = native_model.LINK_V, native_model.LINK_C
        row = dict(resource=name, S=s, A=A, c_over_v=c / v, photons=(v / VAC - 1) / 2, entangled=s < 1, acc={})
        m.noise_in_eval = True
        for shots in (3, 10, 40):
            torch.manual_seed(1)
            m.noise = dict(shots=shots, gain=None, simulate=True, readout="pairs")
            p = torch.cat([m(c_) for c_ in ids.split(64)])
            row["acc"][shots] = float((p.argmax(1) == y).float().mean())
        out["rows"].append(row)
        print(f"{name}: c/v {c / v:.3f}, photons {row['photons']:.2f}, " +
              ", ".join(f"{k} readings {x:.4f}" for k, x in row["acc"].items()), flush=True)
json.dump(out, open(HERE / "results" / "step11_resource.json", "w"), indent=1)
