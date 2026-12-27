"""Accuracy at few shots, every nonlinearity read from simulated light (native_model.py, simulate=True).

    python step5_test.py TAG [TAG ...] [--n 2048]     # rw = Reading Why's esnli_Born-ap_b2_s0_e20, both settings
Writes results/step5_test_<tag>.json.
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import sys

import torch

import paths  # noqa: F401  (the path to vendor/reading_why)
paths.use("reading")
import models
from load_phase import HERE, load

a = sys.argv[1:]
n_test = int(a[a.index("--n") + 1]) if "--n" in a else 2048
dev = "cuda" if torch.cuda.is_available() else "cpu"
for tag in [t for i, t in enumerate(a) if not t.startswith("--") and (i == 0 or a[i - 1] != "--n")]:
    if tag.startswith("rw"):                                      # rw, rw1, rw2: Reading Why's seeds
        _, d, _ = load(ref := "esnli_NativeBorn-n40links-ap-pr_b2_s0_e20")   # its data only
        m = models.build("NativeBorn-ap", len(d["words"]), 3, blocks=2, max_len=d["x_test"].shape[1])
        m.load_state_dict(torch.load(HERE / "results" / f"esnli_Born-ap_b2_s{tag[2:] or 0}_e20.pt", map_location="cpu"))
        m.re_only = False
    else:
        m, d, _ = load(tag)
    m = m.float().to(dev).eval()
    ids, y = torch.tensor(d["x_test"][:n_test], device=dev), torch.tensor(d["y_test"][:n_test], device=dev)
    out = dict(tag=tag, n=n_test, rows=[])
    with torch.no_grad():
        m.noise_in_eval = False
        p0 = torch.cat([m(c) for c in ids.split(128)])
        out["exact"] = float((p0.argmax(1) == y).float().mean())
        print(f"{tag}: noiseless {out['exact']:.4f}", flush=True)
        m.noise_in_eval = True
        for gain in (None,):
            for shots in (3, 10, 20, 40, 100):
                torch.manual_seed(1)
                m.noise = dict(shots=shots, gain=gain, simulate=True, readout="pairs" if gain is None else None)
                size = 64 if gain is None else max(1, min(32, 3000 // shots))
                p = torch.cat([m(c) for c in ids.split(size)])
                row = dict(gain=gain, shots=shots, accuracy=float((p.argmax(1) == y).float().mean()),
                           same=float((p.argmax(1) == p0.argmax(1)).float().mean()), dP=float((p - p0).abs().max(1).values.mean()))
                out["rows"].append(row)
                print(f"  {'links' if gain is None else f'{gain} dB'} shots {shots:4d}: accuracy {row['accuracy']:.3f} same {row['same']:.3f} |dP| {row['dP']:.3f}", flush=True)
    json.dump(out, open(HERE / "results" / f"step5_test_{tag}.json", "w"), indent=1)
