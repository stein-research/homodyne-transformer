"""Let a TD-Born story model write (word level, TinyStories): sample from its own P_v, sharpened p^(1/T).

    python td_story.py TAG [--prompt "..."] [--words 80] [--shots 0] [--n 2] [--seed 0]
--shots n reads every attention and MLP product from simulated links with n readings each (the readout stays on the
computer). The checkpoint written during training works too.
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import argparse
import json

import torch

import td_lm
import tinywords

p = argparse.ArgumentParser()
p.add_argument("tag")
p.add_argument("--prompt", default="Once upon a time, there was a little")
p.add_argument("--words", type=int, default=80)
p.add_argument("--temp", type=float, default=0.8)
p.add_argument("--shots", type=int, default=0)
p.add_argument("--n", type=int, default=2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--live", action="store_true", help="also print each new piece of text as it is written, one per "
               "line as a JSON string (for the demo); the story is the same")
a = p.parse_args()
torch.set_num_threads(4)
words, index = tinywords.vocab()
cfg = json.load(open(td_lm.HERE / "results" / f"{a.tag}.json"))
m = td_lm.build(cfg.get("both", False), cfg.get("rope", False)).double().eval()
m.load_state_dict(torch.load(td_lm.HERE / "results" / f"{a.tag}.pt", map_location="cpu"))
if a.shots:
    m.noise, m.noise_in_eval = dict(shots=a.shots, simulate=True), True
g = torch.Generator().manual_seed(a.seed)
torch.manual_seed(a.seed)                     # the links' noise draws too
for k in range(a.n):
    ids = [index.get(t, tinywords.UNK) for t in tinywords.tokens(a.prompt)]
    said = tinywords.decode(ids, words).replace("\n\n", " <eos>")
    if a.live:
        print("+" + json.dumps(said), flush=True)
    with torch.no_grad():
        for _ in range(a.words):
            P = m.probs(torch.tensor([ids[-128:]]))[0, -1]
            P[[0, tinywords.UNK]] = 0
            P = P.clamp(min=0) ** (1 / a.temp)
            nxt = int(torch.multinomial(P / P.sum(), 1, generator=g))
            ids.append(nxt)
            if a.live:
                now = tinywords.decode(ids, words).replace("\n\n", " <eos>")
                print("+" + json.dumps(now[len(said):] if now.startswith(said) else "\n" + now), flush=True)
                said = now
            if nxt == tinywords.EOS:
                break
    print(f"--- {a.tag}, sample {k + 1}{f', links {a.shots} readings' if a.shots else ''}")
    print(tinywords.decode(ids, words).replace("\n\n", " <eos>"), flush=True)
