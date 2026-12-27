"""Constants of the machine model (hbar = 1, vacuum 1/2): the initialized modes, their mean, and a gate's noise."""
import pathlib
import sys
sys.path[:0] = sorted(str(p) for p in pathlib.Path(__file__).resolve().parents[1].iterdir()
                      if p.is_dir() and p.name != "__pycache__")       # the folders of src/: modules import by name
S0, A0 = 0.5 * 10 ** -0.2, 0.5 * 10 ** 0.7                    # 2 dB squeezed, 7 dB anti-squeezed (mqc3 docs)
HW = (S0 + A0) / 2
GATE = 10 ** -0.5                                             # e^{-2r} of a 5 dB resource, per gate: a MODEL
S_RES, A_RES = 0.5 * 10 ** -0.5, 0.5 * 10                    # the lattice resource: 5 dB squeezed, 10 dB anti
