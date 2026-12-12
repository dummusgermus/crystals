"""Stage A3 (GRACE venv, GPU): defect relaxation at FIXED STRAIN = in the pristine strained cell.
The colleague box-relaxed every defect at 0 % (volume changes up to a few %, shear) and scaled that box, so his defect cells
differ from the pristine cell they are compared with: E_def and the relaxation energy then contain P*dV work (tens of eV at
-10 %) and host cell-shape relaxation. Here: start = our relaxed structure (relaxed/<system>.pkl) in fractional coordinates
placed into the pristine strained cell H(s), positions-only relaxation as relax_strain.py.
    python -I displacement/strain/relax_fixed.py --part k --nparts n -> strain/relaxed_fc/<system>.pkl {(case, s): pos1, pe1, ...}
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from io_strain import defects, path, read, systems  # noqa: E402
from relax_strain import POT, relax  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    from tensorpotential.calculator import TPCalculator
    from tensorpotential import constants as C
    calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
    os.makedirs(os.path.join(HERE, "relaxed_fc"), exist_ok=True); t0 = time.time()
    for sy in systems()[a.part:: a.nparts]:
        out_f = os.path.join(HERE, "relaxed_fc", f"{sy}.pkl")
        done = pickle.load(open(out_f, "rb")) if os.path.exists(out_f) else {}
        X0 = pickle.load(open(os.path.join(HERE, "relaxed", f"{sy}.pkl"), "rb"))
        A, B = sy.split("-")[:2]
        for case, fid, X in defects(sy):
            n_new = 0
            for (c, s), x in sorted(X0.items()):
                if c != case or (case, s) in done:
                    continue
                P = read(path(sy, "pristine", None, None, s)); H = P["cell"]
                sym = [A if t == 1 else B for t in P["type"]]; sym[fid - 1] = X
                pos = (x["pos1"] @ np.linalg.inv(np.asarray(x["cell"]))) @ H
                t1 = time.time()
                p1, pe1, n, conv, fm = relax(calc, C, sym, pos, H)
                done[(case, s)] = dict(pos1=p1, pe1=pe1.astype(np.float32), steps=n, conv=conv, fmax=fm, cell=H,
                                       e_start_cell1=float(np.asarray(x["pe1"]).sum()), sec=time.time() - t1)
                n_new += 1
            if n_new:
                pickle.dump(done, open(out_f + ".tmp", "wb"), protocol=4); os.replace(out_f + ".tmp", out_f)
                v = [d for (c, _), d in done.items() if c == case]
                print(f"{sy} {case}: {len(v)} strains, steps median {np.median([d['steps'] for d in v]):.0f} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
