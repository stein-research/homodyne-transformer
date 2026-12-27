"""Train a TD-Born Transformer on e-SNLI with the e-SNLI Born Transformer's own trainer (vendor/reading_why/train.py,
same recipe), writing results/<tag>.json and .pt.

    python src/core/train_phase.py --model NativeBorn-n40links-ap-pr --data esnli --blocks 2 --epochs 20 --seed 0 --tag ...
    --n-train N   train on N training pairs drawn at random (seed 0) instead of all 549,367 (the vocabulary stays
                  that of the full split, so the model reads every pair the paper's models read); for a quick run
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import os
import pathlib
import sys

import paths  # noqa: E402
paths.use("reading")
HERE = paths.ROOT
BT = paths.ROOT / "vendor" / "reading_why"
import native_model  # noqa: E402,F401  (registers NativeBorn)
import models  # noqa: E402

os.chdir(HERE)
if "--n-train" in sys.argv:
    i = sys.argv.index("--n-train")
    n_train = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    import numpy as np
    import synth
    _get = synth.get

    def _subset(name, *a, **kw):
        d = _get(name, *a, **kw)
        keep = np.sort(np.random.default_rng(0).permutation(len(d["x_train"]))[:n_train])
        for k in ("x_train", "y_train", "gt_train"):
            if k in d:
                d[k] = d[k][keep]
        print(f"training on {len(keep):,} of the training pairs", flush=True)
        return d
    synth.get = _subset
src = (BT / "train.py").read_text().replace("from models import BHR, build, count",
                                            "from models import BHR, count\nbuild = models.build\nimport models")
g = {"__name__": "__main__", "__file__": str(BT / "train.py"), "models": models}

# Progress for the notebook: one line "@progress <step> <steps>" every 20 training steps (the learning-rate schedule
# steps once a batch). Nothing about the training changes.
import json  # noqa: E402
import torch  # noqa: E402
_step = torch.optim.lr_scheduler.LambdaLR.step
_count = [-1]                                            # the schedule steps once when it is made


def _progress(self, *a, **kw):
    _count[0] += 1
    if _count[0] > 0 and (_count[0] % 20 == 0 or _count[0] == g.get("steps")):
        print(f"@progress {_count[0]} {g.get('steps')}", flush=True)
    return _step(self, *a, **kw)


torch.optim.lr_scheduler.LambdaLR.step = _progress
try:
    exec(compile(src, str(BT / "train.py"), "exec"), g)
except KeyboardInterrupt:                                # stopped (the notebook's Stop): keep the model as it is
    args, model, hist = g["args"], g.get("model"), g.get("hist", [])
    if model is None:
        raise
    tag = args.tag or f"{args.data}_{args.model}_b{args.blocks}_s{args.seed}"
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), f"results/{tag}.pt")
    json.dump(dict(vars(args), tag=tag, stopped_at_step=_count[0], steps=g.get("steps"), history=hist,
                   test_acc=hist[-1]["test_acc"] if hist else None), open(f"results/{tag}.json", "w"), indent=1)
    print(f"{tag}: stopped at step {_count[0]} of {g.get('steps')}; the model as it was is saved", flush=True)
