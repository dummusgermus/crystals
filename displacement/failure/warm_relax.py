"""Hybrid test, stage 2 (GRACE venv): relax each cell from the model-predicted positions with the planar protocol
(mixed/grace_relax.relax: c vector only, FIRE then LBFGS, fmax 1e-3 eV/A).
    python -I displacement/failure/warm_relax.py <inputs.pkl> <out.pkl> --part k --nparts n
"""
import argparse
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(DISP, "mixed")); sys.path.insert(0, DISP)
from grace_relax import POT, relax  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
a = ap.parse_args()
from tensorpotential.calculator import TPCalculator  # noqa: E402
from tensorpotential import constants as C  # noqa: E402
calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
cells = pickle.load(open(a.inp, "rb"))["cells"][a.part:: a.nparts]
t0 = time.time(); out = []
for k, c in enumerate(cells):
    sym = [c["elements"][t - 1] for t in c["types"]]
    t1 = time.time()
    r = relax(calc, C, sym, c["pos_pred"], c["cell0"], 1e-3, 3000)
    out.append(dict(id=c["id"], warm_steps=r["steps"], warm_conv=r["conv"], warm_pe_start=float(r["pe0"].sum()),
                    warm_pe1=float(r["pe1"].sum()), warm_pos1=r["pos1"], warm_cell1=r["cell1"], warm_fmax_start=float(
                        (r["force0"] ** 2).sum(1).max() ** 0.5), sec=time.time() - t1))
    print(f"{k + 1}/{len(cells)} {c['folder']} warm {r['steps']} vs cold {c['cold_steps']} steps | {time.time() - t0:.0f}s", flush=True)
pickle.dump(out, open(a.out, "wb"), protocol=4)
print("done", len(out), "->", a.out, flush=True)
