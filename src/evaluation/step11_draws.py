"""Step 11, check: how much does e-SNLI accuracy move between sets of random link draws? TD-Born noise-trained seed 0,
2,048 test pairs, the paper's resource, 10 readings, three draw seeds, on a CPU in float64 (step11_resource.py uses float32; both give 74.6 % at draw seed 1).
Writes results/step11_draws.json.
    python step11_draws.py [TAG]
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

tag = next((t for t in sys.argv[1:] if not t.startswith("--")), "esnli_NativeBorn-n40links-ap-pr_b2_s0_e20")
torch.set_num_threads(4)
m, d, _ = load(tag)
m = m.double().eval()
ids, y = torch.tensor(d["x_test"][:2048]), torch.tensor(d["y_test"][:2048])
out = dict(tag=tag, n=2048, shots=10, link_v=native_model.LINK_V, link_c=native_model.LINK_C, acc={})
m.noise_in_eval = True
with torch.no_grad():
    for sd in (1, 2, 3):
        torch.manual_seed(sd)
        m.noise = dict(shots=10, gain=None, simulate=True, readout="pairs")
        p = torch.cat([m(c) for c in ids.split(64)])
        out["acc"][sd] = float((p.argmax(1) == y).float().mean())
        print(f"draw seed {sd}: {out['acc'][sd]:.4f}", flush=True)
json.dump(out, open(HERE / "results" / "step11_draws.json", "w"), indent=1)
