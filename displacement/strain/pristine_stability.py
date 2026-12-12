"""Host-lattice stability under strain (GRACE venv, GPU): is the strained PRISTINE C15 cell a minimum?
Pristine cell at strain s (the colleague's dump = exact scaled 0 % lattice), random displacement sigma 0.02 A (seed 0),
fixed cell, relax as relax_strain.py. Unstable host: energy drops by > 1 meV/atom (rattle energy removed by comparing
with the unrattled pristine) -> the defect cells at that strain show a collective (far-field) lattice transformation.
    python -I displacement/strain/pristine_stability.py --part k --nparts n -> strain/pristine_stab/<system>.pkl
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from io_strain import STRAINS, path, read, systems  # noqa: E402
from relax_strain import POT, relax  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    from tensorpotential.calculator import TPCalculator
    from tensorpotential import constants as C
    calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
    os.makedirs(os.path.join(HERE, "pristine_stab"), exist_ok=True); t0 = time.time()
    for sy in systems()[a.part:: a.nparts]:
        out_f = os.path.join(HERE, "pristine_stab", f"{sy}.pkl")
        if os.path.exists(out_f):
            continue
        A, B = sy.split("-")[:2]; res = {}
        for s in STRAINS:
            P = read(path(sy, "pristine", None, None, s)); sym = [A if t == 1 else B for t in P["type"]]
            pos = P["pos"] - P["origin"]; rng = np.random.default_rng(0)
            from ase import Atoms
            at = Atoms(symbols=sym, positions=pos, cell=P["cell"], pbc=True); at.calc = calc; e_ref = float(at.get_potential_energy())
            p1, pe1, n, conv, fm = relax(calc, C, sym, pos + rng.normal(0, 0.02, pos.shape), P["cell"])
            f = (p1 - pos) @ np.linalg.inv(P["cell"]); f -= np.round(f); d = f @ P["cell"]; d -= d.mean(0)
            res[s] = dict(e_ref=e_ref, e1=float(pe1.sum()), dE_atom=(float(pe1.sum()) - e_ref) / len(sym) * 1000,
                          dmax=float(np.linalg.norm(d, axis=1).max()), steps=n, conv=conv)
        pickle.dump(res, open(out_f, "wb"))
        print(f"{sy}: unstable strains {[s for s in STRAINS if res[s]['dE_atom'] < -1]} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
