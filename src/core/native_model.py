"""NativeBorn: a transformer whose every nonlinearity is one operation of a time-domain homodyne machine (step 5).

The operation, corr(a, b): a loud carrier (step4_native.py) runs past a set of taps. Tap t takes the share
|c_t|^2 / P of it, P = sum |c_t|^2 over that carrier's taps, and is read by homodyne at the angle arg c_t. The mean
product of two outcomes, times the known P / V (V the carrier's variance), is Re(c_s conj(c_t)). Magnitudes and angles
both enter the light: magnitudes as beam-splitter ratios, angles at the detector. Used for
    attention   Re<q_i|k_j>, one carrier per channel past all query and key taps; w_ij = Re<q_i|k_j>^2 / row sum
    MLP         Re[(W_1 h)_d conj((W_2 h)_d)], one carrier per slot and channel, two taps
    readout     |phi_b|^2 = Re(phi_b conj(phi_b)), one carrier per output, two taps
                (on links this reads cos 0 and the light says nothing: test with noise["readout"] = "pairs", which
                reads Re(x_t conj x_u) between words, phi = sum_t x_t; step7_readout.py)
Against Reading Why's model only the attention changes (the real part alone: one detector setting, not two). All
linear maps, the squares of the measured overlaps, the row sums and the sums over channels are on the computer.
Noiseless, the score is Reading Why's kind of ratio of polynomials: with the denominators held its evidence is exact.

Two readouts. gain=dB: the carrier above, whose gain is mostly feedforward numbers (step6_links.py). gain=None: the
lattice's own links. Each tap pair is an entangled pair the machine makes anyway, both halves read at arg c_s and
-arg c_t; the light gives the cosine, with no gate, and the computer multiplies the magnitudes back.
Noise, `noise` = dict(shots=n, gain=dB or None), a MODEL (5 dB resource, every gate adds 10^-0.5):
    surrogate   (training) independent Gaussian errors of the right variance for each reading
    simulate=True  (test)  shots drawn through the chain of beam splitters, so errors are shared as on the machine
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import math

import torch

import paths
paths.use("reading")
import models  # noqa: E402  (Reading Why's models.py, vendor/reading_why)
from models import GUARD, BornTransformer, _free  # noqa: E402
from step4_const import A0, A_RES, GATE, HW, S0, S_RES  # noqa: E402


def carrier_var(gain_db):
    g = 10 ** (gain_db / 10)
    big, small = (A0 * g + GATE, S0 / g + GATE) if gain_db else (A0, S0)
    return (big + small) / 2 + GATE


LOCAL = HW + GATE                                             # a tap's own noise: its fresh mode and one gate


LINK_V, LINK_C = (A_RES + S_RES) / 2, (A_RES - S_RES) / 2     # variance and covariance of one link (step6_links.py)


RECORD = None   # a list to collect every product sent to the light as (kind, a, b), Re(a conj b); step12_mqc3.py


def record(kind, a, b):
    if RECORD is not None:
        a, b = torch.broadcast_tensors(a.detach(), b.detach())
        keep = (a * b.conj()).abs() > 0
        RECORD.append((kind, a[keep].cpu(), b[keep].cpu()))


def link_shots(mag, o, n):
    """Mean of n link products for overlaps o = mag cos: exact law, a difference of two chi^2."""
    chi = lambda: torch._standard_gamma(torch.full_like(o, n / 2)) * 2 / n
    return ((LINK_V * mag + LINK_C * o) * chi() - (LINK_V * mag - LINK_C * o) * chi()) / 2 / LINK_C


def shots_of(c, n, V):
    """n outcomes of every tap of complex settings c [..., T] on one carrier: x [..., T, n], and f [..., T]: the mean of
    x_s x_t (s before t) over f_s estimates Re(c_s conj(c_t)). The carrier passes the taps in order and picks up each
    gate's noise, which later taps share; f corrects the mean for it and follows from the shares, which are known."""
    T = c.shape[-1]
    p = c.abs() ** 2
    P = p.sum(-1, keepdim=True).clamp(min=1e-30)
    left = P - torch.cumsum(p, -1) + p                        # power still to be shared, this tap included
    r = (p / left.clamp(min=1e-30)).clamp(0, 1)
    ang = torch.angle(c)
    rnd = lambda var: math.sqrt(var) * torch.randn(*c.shape[:-1], n, 2, device=c.device, dtype=p.dtype)
    car, out, f, E = rnd(V), [], [], torch.full_like(P[..., 0], V - HW)
    for t in range(T):
        rt = r[..., t, None, None]
        fresh = rnd(HW)
        tap = rt.sqrt() * car + (1 - rt).sqrt() * fresh + rnd(GATE)
        car = (1 - rt).sqrt() * car - rt.sqrt() * fresh + rnd(GATE)
        a = ang[..., t, None]
        out.append(torch.cos(a) * tap[..., 0] + torch.sin(a) * tap[..., 1])
        f.append(E / V)
        E = E + GATE * P[..., 0] / (left[..., t] - p[..., t]).clamp(min=1e-12 * P[..., 0])
    return torch.stack(out, -2) * (P / V).sqrt()[..., None], torch.stack(f, -1)


class NativeBorn(BornTransformer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.noise, self.noise_in_eval = None, False
        self.re_only = True                                    # False: both settings, Reading Why's |<q|k>|^2
        self.rope = None                                       # per-channel frequencies: the phase after W_q, W_k

    def rotate(self, x):
        """RoPE on light: x_t e^{i omega_e t} for x [B, L, H, e]. On the machine this is only an angle added to the
        detector setting of each tap; Re<q_i|k_j> then sees omega_e (j - i), the distance between the words."""
        t = torch.arange(x.shape[1], device=x.device, dtype=self.rope.dtype)
        ang = (t[:, None] * self.rope[None, :]).unflatten(-1, x.shape[2:])
        return x * torch.polar(torch.ones_like(ang), ang).to(x.dtype)

    def _noisy(self):
        return self.noise is not None and (self.training or self.noise_in_eval)

    def attention_overlap(self, q, k):
        """Re<q_i|k_j> (and Im if not re_only) for q, k [B, L, H, e]: list of [B, H, L, L]."""
        q, k = q.permute(0, 2, 3, 1), k.permute(0, 2, 3, 1)      # [B, H, e, L]
        res = []
        for turn in (1,) if self.re_only else (1, 1j):
            qq = q * turn
            o = torch.einsum("bhei,bhej->bhij", qq.conj(), k).real
            if self._noisy():
                n, links = self.noise.get("attn_shots", self.noise["shots"]), self.noise["gain"] is None   # attn_shots: step13
                V = None if links else carrier_var(self.noise["gain"])
                if links and self.noise.get("simulate"):
                    x = torch.einsum("bhei,bhej->bheij", qq.conj(), k)
                    record("attention", k.unsqueeze(-2), qq.unsqueeze(-1))           # Re(k_j conj q_i)
                    o = link_shots(x.abs(), x.real, n).sum(2)
                elif links:
                    a, b = q.abs() ** 2, k.abs() ** 2
                    ab, sq = torch.einsum("bhei,bhej->bhij", a, b), torch.einsum("bhei,bhej->bhij", (qq ** 2).conj(), k ** 2).real
                    var = ((LINK_V / LINK_C) ** 2 * ab + (ab + sq).clamp(min=0) / 2) / n     # sum of Re^2 = (ab + sq) / 2
                    here = var > 0
                    o = o + torch.randn_like(o) * torch.where(here, var, 1.0).sqrt() * here
                elif self.noise.get("simulate"):
                    L = q.shape[-1]
                    on = (q.abs().sum((1, 2)) + k.abs().sum((1, 2))) > 0
                    o = torch.zeros_like(o)
                    for b in range(q.shape[0]):                  # absent slots have no taps
                        ix = on[b].nonzero()[:, 0]
                        c = torch.stack((qq[b][..., ix], k[b][..., ix]), -1).flatten(-2)       # q_1, k_1, q_2, ...
                        x, f = shots_of(c, n, V)
                        i, j = torch.arange(len(ix)), torch.arange(len(ix))
                        first = torch.minimum(2 * i[:, None], 2 * j[None] + 1).to(f.device)          # the earlier tap
                        W = torch.einsum("hein,hejn->heij", x[..., 0::2, :], x[..., 1::2, :]) / n / f[..., first]
                        o[b][:, ix[:, None], ix] = W.sum(1)
                else:
                    a, b = q.abs() ** 2, k.abs() ** 2
                    floor = LOCAL / V * (a.sum(-1, keepdim=True) + b.sum(-1, keepdim=True))
                    present = ((a.sum(-2) > 0)[..., :, None] & (b.sum(-2) > 0)[..., None, :]).to(o.dtype)
                    var = torch.einsum("bhei,bhej->bhij", a + floor, b + floor) + o ** 2 / q.shape[2]
                    o = (o + torch.randn_like(o) * (var / n).sqrt()) * present
            res.append(o)
        return res

    def squares(self, q, k):
        """Overlaps squared on the computer. The square of a noisy mean is too large by its variance; noise["split"]
        multiplies the means of two halves of the readings instead (unbiased before the cut at 0; same light)."""
        if not (self._noisy() and self.noise.get("split")):
            return sum(o ** 2 for o in self.attention_overlap(q, k))
        keep = self.noise
        self.noise = {**keep, "shots": keep["shots"] // 2}
        s = sum(a * b for a, b in zip(self.attention_overlap(q, k), self.attention_overlap(q, k)))
        self.noise = keep
        return s.clamp(min=0)

    def product(self, a, b):
        """Re(a conj b), one carrier with two taps for each entry."""
        o = (a * b.conj()).real
        if not self._noisy():
            return o
        n = self.noise["shots"]
        if self.noise["gain"] is None and self.noise.get("simulate"):
            record("mlp", a, b)
            return link_shots((a * b.conj()).abs(), o, n)
        if self.noise.get("simulate"):
            x, f = shots_of(torch.stack((a, b), -1), n, carrier_var(self.noise["gain"]))
            return (x[..., 0, :] * x[..., 1, :]).mean(-1) / f[..., 0]
        p, q = a.abs() ** 2, b.abs() ** 2
        S = (p + q).detach() + 1e-30                             # out of the root: the square overflows float32
        p, q, u = p / S, q / S, o / S
        if self.noise["gain"] is None:
            var = (LINK_V / LINK_C) ** 2 * p * q + u ** 2
        else:
            f = LOCAL / carrier_var(self.noise["gain"]) * (p + q)
            var = (p + f) * (q + f) + u ** 2
        return o + torch.randn_like(o) * S * (var / n + 1e-12).sqrt()

    def intensities(self, phi):
        """|phi_b|^2 for every output; negative estimates cut at 0."""
        i = self.product(phi, phi)
        return i.clamp(min=0) if self._noisy() else i

    def pair_readout(self, h):
        """[B, C] class intensities sum_{b in g} |sum_t x_tb|^2, read between WORDS: 2 Re(x_t conj x_u) for t < u from
        links, whose two angles really differ, and the diagonal |x_t|^2 on the computer. (Read as phi conj(phi) both
        angles are equal, the link always answers cos 0 and the light says nothing.) The outputs of a class are first
        rotated to at most d of them, |R_g h| = |T_g h| with T_g square, which changes no intensity."""
        R, res = self._m(self.readout), []
        for g in self.groups:
            i = g.nonzero()[:, 0]
            Rg = R[i] * g[i].sqrt()[:, None]
            x = h @ (torch.linalg.qr(Rg)[1] if len(i) > h.shape[-1] else Rg).T                      # [B, L, <= d]
            t, u = torch.triu_indices(x.shape[1], x.shape[1], 1, device=x.device)
            ab = x[:, t] * x[:, u].conj()
            if self.noise:
                record("readout", x[:, t], x[:, u])
            cross = link_shots(ab.abs(), ab.real, self.noise["shots"]) if self.noise else ab.real
            res.append((x.abs() ** 2).sum((1, 2)) + 2 * cross.sum((1, 2)))
        res = torch.stack(res, 1)
        if self.noise and self.noise.get("clip_stats") is not None:                     # step13: how often the cut acts
            self.noise["clip_stats"].append(res.detach().cpu())
        return res.clamp(min=0)

    def numerators(self, ids, amp, frozen=None):
        fz = _free(frozen)
        h, dh = self.encode(ids, amp, fz), self.d // self.heads
        for blk, (qkvo, wv, u) in enumerate(zip(self.qkvo, self.wv, self.u)):
            m = self._m(qkvo)
            q, k, v = (torch.einsum("btd,ed->bte", h, m[i]).unflatten(-1, (self.heads, dh)) for i in range(3))
            if self.rope is not None:
                q, k = self.rotate(q), self.rotate(k)
            s = self.squares(q, k)
            w = s / (fz(s.sum(-1, keepdim=True)) + GUARD)
            h = self._mix(h, torch.einsum("bhij,bjhe->bihe", w.to(v.dtype), v).flatten(-2) @ m[3].T, blk, 0, 1.0)
            w2 = self._m(wv)
            mid = self.product(h @ w2[0].T, h @ w2[1].T)
            if self.log_gain is not None:
                mid = mid * self.log_gain[blk].exp()
            h = self._mix(h, mid.to(h.dtype) @ self._m(u).T, blk, 1, 1.0)
        if self._noisy() and self.noise.get("readout") in ("pairs", "computer"):
            keep = self.noise
            self.noise = keep if keep["readout"] == "pairs" else None
            num = self.pair_readout(h)
            self.noise = keep
            z = num.sum(-1)
            return num - self.share * z[:, None], fz(z)
        inten = self.intensities((h @ self._m(self.readout).T).sum(1))
        z = inten.sum(-1)
        return inten @ self.groups.T - self.share * z[:, None], fz(z)


def build(name, vocab, n_classes, blocks=1, max_len=32):
    """NativeBorn-ap, NativeBorn-n<shots>g<dB>-ap (carrier) or NativeBorn-n<shots>links-ap: trained with that noise (tested without, unless asked).
    NativeBorn-n<shots>both-ap: links at both settings, i.e. Reading Why's own attention trained with the same noise.
    ...-ap-rope: the position phase moves from the embedding to q and k (RoPE); the added position vector stays.
    ...-pr (last): in training the readout is read as at test, word pairs Re(x_t conj x_u) from links
    (noise["readout"] = "pairs"), instead of noise on the class intensities |phi_b|^2."""
    if name.startswith("NativeBorn"):
        pr = name.endswith("-pr")
        name = name.removesuffix("-pr")
        rope = name.endswith("-rope")
        m = NativeBorn(vocab, n_classes, max_len, d=32, blocks=blocks, complex_=True, add_pos=True, emb_init=1.0, attn="born",
                       no_phase=rope)
        if rope:
            m.rope = torch.nn.Parameter(torch.rand(32) * 2 * math.pi / max_len)
        m.compilable = False
        spec = name.split("-")[1]
        if spec != "ap":
            m.re_only = not spec.endswith("both")
            n, g = (spec[1:].removesuffix("links").removesuffix("both"), None) if spec.endswith(("links", "both")) else spec[1:].split("g")
            m.noise = dict(shots=int(n), gain=None if g is None else float(g))
            if pr:
                m.noise["readout"] = "pairs"
        return m
    return _prev(name, vocab, n_classes, blocks=blocks, max_len=max_len)


_prev = models.build
models.build = build
