"""Where things are: the repository root, results/, and the two vendored code bases (Reading Why's e-SNLI models,
Writing Why's language models). Both have a models.py, so a process uses one of them: paths.use("reading") or
paths.use("writing")."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
VENDOR = {"reading": ROOT / "vendor" / "reading_why", "writing": ROOT / "vendor" / "writing_why"}


def use(which):
    other = [str(p) for k, p in VENDOR.items() if k != which]
    if any(p in sys.path for p in other):
        raise RuntimeError(f"vendor/{which} and the other code base cannot be used in one process")
    if str(VENDOR[which]) not in sys.path:
        sys.path.insert(0, str(VENDOR[which]))
