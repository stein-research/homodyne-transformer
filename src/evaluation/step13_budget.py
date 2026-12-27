"""Equal total readings, and the two sources of spread (step13).

One setting reads the attention at 2n readings and the MLP and readout at n: per pair exactly the readings of two
settings at n (2A n + (M + R) n either way). Each model (three training seeds each) is tested on the first 2,048 test
pairs with three draw seeds; also one setting at n, to separate the spread of training seeds from that of the draws.
Also counts how often the noisy class intensities of the e-SNLI readout fall below 0 and are cut at 0.

    python step13_budget.py            # writes results/step13_budget.json
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import statistics as st

import torch

from load_phase import HERE, load

dev = "cuda" if torch.cuda.is_available() else "cpu"
N, SHOTS, DRAWS = 2048, (3, 10, 20, 40, 100), (1, 2, 3)
out = dict(n=N, shots=SHOTS, draws=DRAWS, acc={}, clip={})
for kind, base in (("one", "n40links"), ("two", "n40both")):
    for seed in range(3):
        m, d, _ = load(f"esnli_NativeBorn-{base}-ap-pr_b2_s{seed}_e20")
        m = m.float().to(dev).eval()
        m.noise_in_eval = True
        ids, y = torch.tensor(d["x_test"][:N], device=dev), torch.tensor(d["y_test"][:N], device=dev)
        modes = (("one", {}), ("one_equal", {"attn_shots": 2})) if kind == "one" else (("two", {}),)
        for name, extra in modes:
            for n in SHOTS:
                for r in DRAWS:
                    torch.manual_seed(r)
                    stats = [] if (name == "one" and n in (3, 10) and r == 1) else None
                    noise = dict(shots=n, gain=None, simulate=True, readout="pairs", clip_stats=stats)
                    if "attn_shots" in extra:
                        noise["attn_shots"] = 2 * n
                    m.noise = noise
                    with torch.no_grad():
                        p = torch.cat([m(c) for c in ids.split(64)])
                    acc = float((p.argmax(1) == y).float().mean())
                    out["acc"].setdefault(f"{name}_s{seed}_n{n}", []).append(acc)
                    if stats is not None:
                        I = torch.cat(stats)
                        out["clip"][f"s{seed}_n{n}"] = dict(classes_cut=float((I < 0).float().mean()),
                                                            pairs_with_a_cut=float((I < 0).any(1).float().mean()),
                                                            pairs_all_cut=float((I <= 0).all(1).float().mean()))
                    print(name, seed, n, r, f"{acc:.4f}", flush=True)
summ = {}
for name in ("one", "one_equal", "two"):
    for n in SHOTS:
        per_seed = [st.mean(out["acc"][f"{name}_s{s}_n{n}"]) for s in range(3)]
        within = [st.stdev(out["acc"][f"{name}_s{s}_n{n}"]) for s in range(3)]
        summ[f"{name}_n{n}"] = dict(mean=st.mean(per_seed), sd_seeds=st.stdev(per_seed), sd_draws=st.mean(within))
out["summary"] = summ
json.dump(out, open(HERE / "results" / "step13_budget.json", "w"), indent=1)
for k, v in summ.items():
    print(k, {a: round(b * 100, 2) for a, b in v.items()})
