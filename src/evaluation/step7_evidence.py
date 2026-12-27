"""Exact evidence on a trained NativeBorn run (test pairs, float64): sum gap, the fall of P_g when the top
word is deleted, and the rank correlation of evidence with single-word deletions.

    python step7_evidence.py TAG [--n 256]        # writes results/step7_evidence_TAG.json
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import sys

import torch

from load_phase import HERE, load
from evidence import evidence  # noqa: E402  (load_phase sets the path)

torch.set_num_threads(6)
a = sys.argv[1:]
tag, n = a[0], int(a[a.index("--n") + 1]) if "--n" in a else 256
m, d, _ = load(tag)
m = m.double().eval()
ids = torch.tensor(d["x_test"][:n])
P = lambda x: torch.cat([m(c) for c in x.split(32)])
with torch.no_grad():
    p = P(ids)
g = p.argmax(1)
ev = torch.cat([evidence(m, c, h)[0] for c, h in zip(ids.split(16), g.split(16))])
own = (p - m.share).gather(1, g[:, None])[:, 0]
out = dict(tag=tag, n=n, sum_gap=(ev.sum(1) - own).abs().max().item())
drop = torch.full(ids.shape, float("nan"), dtype=torch.float64)
with torch.no_grad():
    for t in range(ids.shape[1]):
        cut = ids.clone()
        cut[:, t] = 0
        ok = (ids[:, t] != 0) & (cut != 0).any(1)
        if ok.any():
            drop[ok, t] = (p[ok] - P(cut[ok])).gather(1, g[ok][:, None])[:, 0]
valid = ~drop.isnan()
keep = valid.any(1)
dz = drop.nan_to_num(-9)
top = ev.masked_fill(~valid, -1e9).argmax(1)
rk = lambda x: x.argsort().argsort().double()
rho = [torch.corrcoef(torch.stack((rk(ev[i][valid[i]]), rk(drop[i][valid[i]]))))[0, 1].item() for i in range(n) if valid[i].sum() > 2]
out["deletion"] = dict(evidence=dz.gather(1, top[:, None])[keep, 0].mean().item(), best=dz[keep].max(1).values.mean().item(),
                       mean_word=drop[valid].mean().item(), spearman_median=sorted(rho)[len(rho) // 2])
out["pairs"] = {}
for i in (3763, 3765):
    one = torch.tensor(d["x_test"][i:i + 1])
    with torch.no_grad():
        q = m(one)
    e = evidence(m, one, q.argmax(1))[0][0]
    L = int((one != 0).sum())
    out["pairs"][i] = dict(P=q[0].tolist(), y=int(d["y_test"][i]), words=[d["words"][t] for t in one[0, :L].tolist()], evidence=e[:L].tolist())
print(json.dumps(out, indent=1))
json.dump(out, open(HERE / "results" / f"step7_evidence_{tag}.json", "w"), indent=1)
