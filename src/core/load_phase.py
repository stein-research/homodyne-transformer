"""Load a trained run of this repository (results/), in float64 on the CPU, with its data set (e-SNLI, downloaded
and checked on first use)."""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
import json
import os
import pathlib

import torch

import paths
import native_model  # noqa: F401
import models
import synth

HERE = paths.ROOT


def load(tag):
    cfg = json.load(open(HERE / "results" / f"{tag}.json"))
    d = synth.get(cfg["data"])
    m = models.build(cfg["model"], len(d["words"]), len(d["classes"]), blocks=cfg["blocks"],
                     max_len=d["x_test"].shape[1]).double()
    m.load_state_dict({k: v.double() for k, v in torch.load(HERE / "results" / f"{tag}.pt", map_location="cpu").items()})
    return m.eval(), d, cfg
