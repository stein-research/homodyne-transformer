"""Train PhaseBorn with Reading Why's own train.py (same recipe), writing results/ here.

    ~/venvs/qml/bin/python train_phase.py --model PhaseBorn-ap --data esnli --blocks 2 --epochs 20 --tag ...
"""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import os
import pathlib
import runpy
import sys

import paths  # noqa: E402
paths.use("reading")
HERE = paths.ROOT
BT = paths.ROOT / "vendor" / "reading_why"
import native_model  # noqa: E402,F401  (registers NativeBorn)
import models  # noqa: E402

os.chdir(HERE)
src = (BT / "train.py").read_text().replace("from models import BHR, build, count",
                                            "from models import BHR, count\nbuild = models.build\nimport models")
g = {"__name__": "__main__", "__file__": str(BT / "train.py"), "models": models}
exec(compile(src, str(BT / "train.py"), "exec"), g)
