"""Relabel, stage 2 (GRACE venv): per-atom energies at the new (lower) minimum of every changed planar cell.
    python -I displacement/relabel/best_energies.py  -> relabel/best_{team,gen}_atoms.pkl  {id: pos1, cell1, pe1 (per atom)}
Input: relabel/best_{team,gen}.pkl (analyze_planar.py, after the extra restarts). Single points, same calculator as the labels.
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from planar_rattle import gen_cells, team_cells  # noqa: E402  (also sets up grace_relax on sys.path)
from grace_relax import POT  # noqa: E402


def main():
    from ase import Atoms
    from tensorpotential.calculator import TPCalculator
    from tensorpotential import constants as C
    calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
    for which, cells in (("team", team_cells), ("gen", gen_cells)):
        best = pickle.load(open(os.path.join(HERE, f"best_{which}.pkl"), "rb"))
        ch = {k: v for k, v in best.items() if v["changed"]}
        out = {}
        for c in cells():
            b = ch.get(c["id"])
            if b is None:
                continue
            at = Atoms(symbols=c["sym"], positions=b["pos1"], cell=b["cell1"], pbc=True); at.calc = calc
            e = at.get_potential_energy()
            pe = np.asarray(calc.results[C.PREDICT_ATOMIC_ENERGY]).ravel()[: len(at)].copy()
            assert abs(pe.sum() - b["pe1"]) < 1e-3 * len(at), (c["id"], pe.sum(), b["pe1"], e)
            out[c["id"]] = dict(pos1=b["pos1"], cell1=b["cell1"], pe1=pe, kind=b["kind"])
        pickle.dump(out, open(os.path.join(HERE, f"best_{which}_atoms.pkl"), "wb"), protocol=4)
        print(which, len(out), "of", len(ch), "changed cells", flush=True)


if __name__ == "__main__":
    main()
