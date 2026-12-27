"""TD-Born as a next-word model: Writing Why's headline model (born-x8x2:m4,t16,x1,r16,p2: 2 blocks, d = 32,
|<q|k>|^2 attention, bilinear MLP with 4 forms per output, the 16-pass thermal pair readout over 8,192 words) with its
attention and MLP products read from the lattice's entangled links, as TD-Born's in native_model.py:
  attention  (Re<q|k>)^2 instead of |<q|k>|^2: one detector setting; the reference key too
  MLP        every product Re[(W h)_k conj(V h)_k] from a link
  readout    on the computer (8,192 words would need far more light than the body), not read from light
  --rope     the position phase moved from the embedding to q and k after the maps (rotary): Re<q_i|k_j> then
             sees rope_e (j - i) only, an angle added to the detector settings; the reference key, a prefix mean
             at position i, is rotated with i (distance 0)
Writing Why's code (vendor/writing_why) is imported, never edited; runs are written to results/.

    python td_lm.py train TAG [--shots 40] [--both] [--rope] [--n-train 1000000] [--seed 0]
    python td_lm.py test TAG [--n 2000]              # accuracy at few readings, all products simulated
    python td_lm.py test ww:words_born-therm16p2_s0  # the same for a Writing Why run (both settings)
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
import time

import numpy as np
import torch
import torch.nn.functional as F

import paths  # noqa: E402
paths.use("writing")
HERE = paths.ROOT
import models as lm  # noqa: E402  (Writing Why's models.py)
import tasks  # noqa: E402
from step4_const import A_RES, S_RES  # noqa: E402

LINK_V, LINK_C = (A_RES + S_RES) / 2, (A_RES - S_RES) / 2
R = (LINK_V / LINK_C) ** 2
NAME = "born-x8x2:m4,t16,x1,r16,p2"


def link_shots(mag, o, n):
    """Mean of n link products for products of magnitude mag and real part o: the exact law (native_model.py)."""
    chi = lambda: torch._standard_gamma(torch.full_like(o, n / 2)) * 2 / n
    return ((LINK_V * mag + LINK_C * o) * chi() - (LINK_V * mag - LINK_C * o) * chi()) / 2 / LINK_C


class TDBorn(lm.CausalBorn):
    """noise = dict(shots, simulate): products read from links, n readings each; in training a Gaussian surrogate."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.noise, self.noise_in_eval, self.re_only = None, False, True

    def _noisy(self):
        return self.noise is not None and (self.training or self.noise_in_eval)

    def overlap(self, q, k, mask=None):
        """sum_e Re(conj q_e k_e) (and Im if not re_only) over the head's channels; q [.., e], k [.., e] broadcast
        to [.., e]. Returns the list of real parts read, each [..]."""
        out = []
        for turn in (1,) if self.re_only else (1, 1j):
            x = (q * turn).conj() * k                                     # [.., e], one link each
            o = x.real.sum(-1)
            if self._noisy():
                n = self.noise["shots"]
                if self.noise.get("simulate"):
                    o = link_shots(x.abs(), x.real, n).sum(-1)
                else:
                    S = (x.abs().amax(-1) + 1e-30).detach()
                    xs = x / S[..., None]
                    var = (R * xs.abs() ** 2 + xs.real ** 2).sum(-1) / n
                    o = o + torch.randn_like(o) * S * (var + 1e-30).sqrt()     # 1e-30: no NaN gradient at a zero product
            out.append(o)
        return out

    def product(self, a, b):
        x = a * b.conj()
        o = x.real
        if not self._noisy():
            return o
        n = self.noise["shots"]
        if self.noise.get("simulate"):
            return link_shots(x.abs(), o, n)
        return o + torch.randn_like(o) * ((R * x.abs() ** 2 + o ** 2) / n + 1e-30).sqrt()

    def hidden(self, ids, amp, frozen=None, scores=None):
        fz = lm._free(frozen)
        L, dh = ids.shape[1], self.d // self.heads
        e = self._c(self.emb)[ids] + self._c(self.pos)[:L]
        t = torch.arange(L, device=ids.device, dtype=self.omega.dtype)
        ang = t[:, None] * self.omega[None, :]
        rope = getattr(self, "rope", None)
        if rope is not None:
            ang = torch.zeros_like(ang)                                   # the phase moves to q and k
            rang = (t[:, None] * rope[None, :]).unflatten(-1, (self.heads, dh))
            rot = torch.polar(torch.ones_like(rang), rang)                # [L, H, dh]
        h = e * torch.polar(torch.ones_like(ang), ang) * amp.unsqueeze(-1).to(e.dtype)
        causal = torch.tril(torch.ones(L, L, device=ids.device, dtype=amp.dtype))
        mass_prefix = fz(amp.cumsum(1)) if self.ref else None
        for blk, (qkvo, wv) in enumerate(zip(self.qkvo, self.wv)):
            ga, gm = self.res_gain[blk] if self.res_gain is not None else (1.0, 1.0)
            m = self._c(qkvo)
            z = self._prenorm(h, fz)
            q, k, v = (torch.einsum("btd,ed->bte", z, m[i]).unflatten(-1, (self.heads, dh)) for i in range(3))
            if rope is not None:
                q, k = q * rot.to(q.dtype), k * rot.to(k.dtype)
            qh, kh = q.transpose(1, 2)[:, :, :, None], k.transpose(1, 2)[:, :, None]          # [B, H, L, 1|L, e]
            ov = sum(o ** 2 for o in self.overlap(qh, kh)) * causal       # squares of the readings (no root: 0 at empty slots)
            if self.ref:
                r = self.mean_gain * z.cumsum(1) / (mass_prefix[..., None] + 1e-30).to(h.dtype)
                kr, vr = (torch.einsum("btd,ed->bte", r, m[i]).unflatten(-1, (self.heads, dh)) for i in (1, 2))
                if rope is not None:
                    kr = kr * rot.to(kr.dtype)
                orr = sum(o ** 2 for o in self.overlap(q, kr)).transpose(1, 2)                  # [B, H, L]
            c = ov.amax(-1)
            if self.ref:
                c = torch.maximum(c, orr)
            c = fz(c.detach().clamp(min=1e-30))[..., None]
            s = (ov / c) ** (self.power // 2)
            y = torch.einsum("bhij,bjhe->bihe", s.to(v.dtype), v)
            den = s.sum(-1)
            if self.ref:
                sr = (orr / c[..., 0]) ** (self.power // 2)
                y = y + sr.transpose(1, 2)[..., None].to(vr.dtype) * vr
                den = den + sr
            den = fz(den)
            if scores is not None:
                scores.append((s / (den[..., None] + 1e-30)).detach())
            y = (y / (den.transpose(1, 2)[..., None] + 1e-30).to(y.dtype)).flatten(-2)
            h = h + ga * (y @ m[3].T)
            w = self._c(wv)
            z = self._prenorm(h, fz)
            mid = self.product(z @ w[0].T, z @ w[1].T)
            if self.mlp_mix > 1:
                mid = mid.unflatten(-1, (self.mlp_mix, -1)).sum(-2)
            if self.wide and blk == self.n_blocks - 1:
                return mid, fz
            h = h + gm * (mid.to(h.dtype) @ self._c(self.u[blk]).T)
        return h, fz


def build(both=False, rope=False):
    ref = lm.build(NAME, 8192, 128)
    m = TDBorn.__new__(TDBorn)
    m.__dict__ = ref.__dict__
    m.noise, m.noise_in_eval, m.re_only = None, False, not both
    if rope:
        m.rope = torch.nn.Parameter(torch.rand(m.d) * 2 * math.pi / 128)
    return m


def evaluate(model, x, y, step=50):
    model.eval()
    hits = nll = n = 0
    with torch.no_grad():
        for i in range(0, len(x), step):
            lp = torch.log(model.probs(x[i:i + step]).clamp(min=1e-12))
            yy = y[i:i + step]
            k = yy != -100
            hits += (lp.argmax(-1)[k] == yy[k]).sum().item()
            nll += F.nll_loss(lp[k], yy[k], reduction="sum").item()
            n += k.sum().item()
    model.train()
    return hits / n, math.exp(nll / n)


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    d = tasks.get("tinywords", n_train=a.n_train)
    xtr, ytr = torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"])
    xte, yte = torch.tensor(d["x_test"], device=dev), torch.tensor(d["y_test"], device=dev)
    model = build(a.both, a.rope).to(dev)
    if a.shots:
        model.noise = dict(shots=a.shots)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    steps = math.ceil(len(xtr) / a.batch)
    warm = int(0.02 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    print(f"{a.tag}: {NAME}, shots {a.shots}, re_only {model.re_only}, rope {a.rope}, params {lm.count(model)}", flush=True)
    t0, run, perm = time.time(), 0.0, torch.randperm(len(xtr))
    for s, i in enumerate(range(0, len(xtr), a.batch)):
        idx = perm[i:i + a.batch]
        ids, y = xtr[idx].to(dev).long(), ytr[idx].to(dev).long()
        loss = -model.log_prob(ids, y).sum() / (y >= 0).sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run += loss.item()
        if not math.isfinite(loss.item()):
            raise SystemExit(f"loss {loss.item()} at step {s}")
        if (s + 1) % 1000 == 0:
            acc, ppl = evaluate(model, xte[:500], yte[:500])
            print(f"  step {s + 1}/{steps} loss {run / 1000:.4f} test500 acc {acc:.4f} ppl {ppl:.2f} ({time.time() - t0:.0f} s)",
                  flush=True)
            run = 0.0
            torch.save(model.state_dict(), HERE / "results" / f"{a.tag}.pt")
    acc, ppl = evaluate(model, xte, yte)
    torch.save(model.state_dict(), HERE / "results" / f"{a.tag}.pt")
    out = dict(vars(a), model=NAME, test_acc=acc, test_ppl=ppl, seconds=time.time() - t0)
    json.dump(out, open(HERE / "results" / f"{a.tag}.json", "w"), indent=1)
    print(f"{a.tag}: test acc {acc:.4f} ppl {ppl:.3f} ({out['seconds']:.0f} s)", flush=True)


def test(a):
    dev = "cuda"
    ww = a.tag.startswith("ww:")                       # ww:<tag>: a Writing Why run (both settings, never noise-trained)
    src = HERE / "results"
    name = a.tag[3:] if ww else a.tag
    cfg = json.load(open(src / f"{name}.json"))
    if ww:
        assert cfg["model"] == NAME, cfg["model"]
        cfg["both"] = True
    d = tasks.get("tinywords", n_train=1)
    x, y = torch.tensor(d["x_test"][:a.n], device=dev), torch.tensor(d["y_test"][:a.n], device=dev)
    model = build(cfg.get("both", False), cfg.get("rope", False)).to(dev)
    model.load_state_dict(torch.load(src / f"{name}.pt", map_location=dev))
    out = dict(tag=a.tag, n=a.n, rows=[])
    acc, ppl = evaluate(model, x, y, step=25)
    out["exact"] = dict(accuracy=acc, ppl=ppl)
    print(f"{a.tag}: noiseless acc {acc:.4f} ppl {ppl:.2f}", flush=True)
    model.noise_in_eval = True
    for shots in (10, 40, 100):
        torch.manual_seed(1)
        model.noise = dict(shots=shots, simulate=True)
        acc, ppl = evaluate(model, x, y, step=10)
        out["rows"].append(dict(shots=shots, accuracy=acc, ppl=ppl))
        print(f"  links shots {shots:4d}: acc {acc:.4f} ppl {ppl:.2f}", flush=True)
    json.dump(out, open(HERE / "results" / f"td_lm_test_{a.tag.replace(':', '_')}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train", "test"))
    p.add_argument("tag")
    p.add_argument("--shots", type=int, default=0)
    p.add_argument("--both", action="store_true", help="both detector settings: Writing Why's |<q|k>|^2")
    p.add_argument("--rope", action="store_true", help="rotary position phase on q and k after the maps")
    p.add_argument("--n-train", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.032)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    train(a) if a.what == "train" else test(a)
